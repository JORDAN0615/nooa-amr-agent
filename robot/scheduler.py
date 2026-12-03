"""排程：一個排程 = 名稱 + cron 時間 + 一句指令；時間到了，把那句指令當成操作員打的話交給 agent（2026-12-03）。

  - 存在 <專案>/runs/schedules.db（SQLite，不管從哪個目錄啟動），重開 UI server 也在。只有 UI server（frontend/server.py）開著時會觸發。
  - cron 是標準 5 欄、Mac 的本地時間：分 時 日 月 星期（0 或 7 = 週日，1-5 = 週一到週五）。
    支援 *、數字、a-b、*/n、a-b/n、逗號。日和星期都有指定時，照 cron 慣例任一個符合就算。
  - 到點時不能跑（還在跑上一句、E-STOP、沒連上車子）就跳過並記下原因，不排隊、不事後補跑；
    UI server 關著的時間錯過的也不補。
  - 每次觸發記一筆 job_runs（開始、結束、結果或跳過原因），list_schedules 看得到。

給 agent 用的 tools 在 robot/skills/schedule.py；UI server 用 ScheduleRunner 每 tick_s 秒檢查一次。
"""
from __future__ import annotations

import asyncio
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Awaitable, Callable

from robot.paths import project_path

FIELDS = (("minute", 0, 59), ("hour", 0, 23), ("day", 1, 31), ("month", 1, 12), ("weekday", 0, 7))
NAME_RE = re.compile(r"^[\w\-]{1,40}$")          # \w 含中文


class CronError(ValueError):
    pass


def _field(spec: str, lo: int, hi: int, name: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        step = 1
        if "/" in part:
            part, s = part.split("/", 1)
            if not s.isdigit() or int(s) < 1:
                raise CronError(f"bad step '/{s}' in the {name} field")
            step = int(s)
        if part == "*":
            a, b = lo, hi
        elif "-" in part:
            x, y = part.split("-", 1)
            if not (x.isdigit() and y.isdigit()):
                raise CronError(f"bad range '{part}' in the {name} field")
            a, b = int(x), int(y)
        elif part.isdigit():
            a = int(part)
            b = hi if step > 1 else a
        else:
            raise CronError(f"bad value '{part}' in the {name} field (use numbers, *, a-b, */n)")
        if not (lo <= a <= b <= hi):
            raise CronError(f"{name} must be within {lo}-{hi} (got '{part}')")
        out |= set(range(a, b + 1, step))
    if name == "weekday" and 7 in out:
        out = (out - {7}) | {0}
    return out


class Cron:
    def __init__(self, expr: str):
        parts = expr.split()
        if len(parts) != 5:
            raise CronError(f"cron needs 5 fields (minute hour day month weekday), got {len(parts)}: '{expr}'")
        self.expr = " ".join(parts)
        self.minute, self.hour, self.day, self.month, self.weekday = (
            _field(p, lo, hi, n) for p, (n, lo, hi) in zip(parts, FIELDS))
        self.day_any, self.weekday_any = parts[2] == "*", parts[4] == "*"

    def _day_ok(self, d: datetime) -> bool:
        if d.month not in self.month:
            return False
        dom = d.day in self.day
        dow = (d.weekday() + 1) % 7 in self.weekday              # Python 週一 = 0；cron 週日 = 0
        if self.day_any or self.weekday_any:
            return dom and dow
        return dom or dow

    def next_after(self, t: float) -> float | None:
        """t 之後（不含 t 那一分鐘的開頭之前）下一次觸發的時間；兩年內都沒有就 None。"""
        d = datetime.fromtimestamp(t).replace(second=0, microsecond=0) + timedelta(minutes=1)
        end = d + timedelta(days=732)
        while d < end:
            if not self._day_ok(d):
                d = (d + timedelta(days=1)).replace(hour=0, minute=0)
                continue
            if d.hour not in self.hour:
                d = (d + timedelta(hours=1)).replace(minute=0)
                continue
            if d.minute not in self.minute:
                d += timedelta(minutes=1)
                continue
            return d.timestamp()
        return None

    def next_times(self, t: float, n: int) -> list[float]:
        out = []
        while len(out) < n:
            nxt = self.next_after(t)
            if nxt is None:
                break
            out.append(nxt)
            t = nxt
        return out

    def min_gap_min(self, t: float, n: int = 60) -> float | None:
        ts = self.next_times(t, n)
        gaps = [(b - a) / 60 for a, b in zip(ts, ts[1:])]
        return min(gaps) if gaps else None


def fmt(t: float) -> str:
    wd = "一二三四五六日"[datetime.fromtimestamp(t).weekday()]
    return time.strftime(f"%m/%d（{wd}）%H:%M", time.localtime(t))


SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    name TEXT PRIMARY KEY,
    cron TEXT NOT NULL,
    prompt TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    created REAL NOT NULL,
    updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS job_runs (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    due REAL NOT NULL,
    started REAL,
    ended REAL,
    status TEXT NOT NULL,          -- running / done / asked / stopped / failed / skipped
    message TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS job_runs_name ON job_runs(name, due);
"""


@dataclass
class Job:
    name: str
    cron: str
    prompt: str
    enabled: bool
    created: float
    updated: float


class ScheduleStore:
    def __init__(self, path: str | Path = "runs/schedules.db"):
        self.path = project_path(path)                  # 相對路徑一律接在專案根目錄下
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    @classmethod
    def from_cfg(cls, cfg: dict | None) -> "ScheduleStore":
        return cls((cfg or {}).get("db", "runs/schedules.db"))

    def close(self) -> None:
        self.db.close()

    @staticmethod
    def _job(r: sqlite3.Row) -> Job:
        d = dict(r)
        d["enabled"] = bool(d["enabled"])
        return Job(**d)

    def upsert(self, name: str, cron: str, prompt: str) -> tuple[Job, bool]:
        """新增或修改（同名就改）。回傳 (job, 是不是新的)。"""
        Cron(cron)
        now = time.time()
        old = self.get(name)
        if old is None:
            self.db.execute("INSERT INTO jobs (name, cron, prompt, enabled, created, updated) VALUES (?,?,?,1,?,?)",
                            (name, cron, prompt, now, now))
        else:
            self.db.execute("UPDATE jobs SET cron = ?, prompt = ?, enabled = 1, updated = ? WHERE name = ?",
                            (cron, prompt, now, name))
        self.db.commit()
        return self.get(name), old is None

    def get(self, name: str) -> Job | None:
        r = self.db.execute("SELECT * FROM jobs WHERE name = ?", (name,)).fetchone()
        return self._job(r) if r else None

    def jobs(self) -> list[Job]:
        return [self._job(r) for r in self.db.execute("SELECT * FROM jobs ORDER BY created")]

    def set_enabled(self, name: str, enabled: bool) -> bool:
        cur = self.db.execute("UPDATE jobs SET enabled = ?, updated = ? WHERE name = ?",
                              (int(enabled), time.time(), name))
        self.db.commit()
        return cur.rowcount > 0

    def delete(self, name: str) -> bool:
        cur = self.db.execute("DELETE FROM jobs WHERE name = ?", (name,))
        self.db.commit()
        return cur.rowcount > 0                         # 觸發紀錄留著（之後還查得到）

    def add_run(self, name: str, due: float, status: str, message: str = "", started: float | None = None) -> int:
        cur = self.db.execute("INSERT INTO job_runs (name, due, started, status, message) VALUES (?,?,?,?,?)",
                              (name, due, started, status, message))
        self.db.commit()
        return cur.lastrowid

    def finish_run(self, run_id: int, status: str, message: str = "") -> None:
        self.db.execute("UPDATE job_runs SET ended = ?, status = ?, message = ? WHERE id = ?",
                        (time.time(), status, message, run_id))
        self.db.commit()

    def runs(self, name: str | None = None, limit: int = 5) -> list[dict]:
        if name:
            rows = self.db.execute("SELECT * FROM job_runs WHERE name = ? ORDER BY due DESC LIMIT ?", (name, limit))
        else:
            rows = self.db.execute("SELECT * FROM job_runs ORDER BY due DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def due(self, last: float, now: float) -> list[tuple[Job, float]]:
        """(last, now] 之間到點的排程（每個最多一次：tick 間隔內到點好幾次也只跑一次）。"""
        out = []
        for j in self.jobs():
            if not j.enabled:
                continue
            nxt = Cron(j.cron).next_after(last)
            if nxt is not None and nxt <= now:
                out.append((j, nxt))
        return out


class ScheduleRunner:
    """UI server 每 tick 呼叫 tick(last, now)：到點的排程要嘛開始跑，要嘛記成跳過。
    can_run() 回傳不能跑的原因（None = 可以）；start(job) 要「當場」開始跑那句指令（同一個 tick 的下一個排程
    才看得到它在忙），回傳一個會給出 (status, message) 的 awaitable。"""

    def __init__(self, store: ScheduleStore, can_run: Callable[[], str | None],
                 start: Callable[[Job], Awaitable[tuple[str, str]]], log: Callable[[str], None] = print):
        self.store, self.can_run, self.start, self.log = store, can_run, start, log
        self.tasks: set[asyncio.Task] = set()

    def tick(self, last: float, now: float) -> list[int]:
        ids = []
        for job, due in self.store.due(last, now):
            why = self.can_run()
            if why:
                ids.append(self.store.add_run(job.name, due, "skipped", why))
                self.log(f"[schedule] {job.name}（{fmt(due)}）跳過：{why}")
                continue
            rid = self.store.add_run(job.name, due, "running", started=time.time())
            ids.append(rid)
            self.log(f"[schedule] {job.name}（{fmt(due)}）開始：{job.prompt}")
            try:
                aw = self.start(job)
            except Exception as e:
                self.store.finish_run(rid, "failed", repr(e))
                continue
            task = asyncio.ensure_future(self._run(job, rid, aw))
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)
        return ids

    async def _run(self, job: Job, rid: int, aw) -> None:
        try:
            status, message = await aw
        except asyncio.CancelledError:
            status, message = "stopped", "cancelled (the UI server is shutting down)"
        except Exception as e:
            status, message = "failed", repr(e)
        self.store.finish_run(rid, status, message)
        self.log(f"[schedule] {job.name} 結束：{status}")

"""機器人的記憶：拍照 → VLM 描述 → 存起來；之後依時間、地點、關鍵字撈出來（2026-12-03）。

設計（Jordan 2026-12-03 定的）：
  - 存在 Mac 的專案目錄：<專案>/runs/memory/memory.db（SQLite）＋ <日期>/*.jpg，不管從哪個目錄啟動（robot/paths.py）。保存 retention_days（30）天，舊的自動刪。
  - 每一張照片一筆 observation：時間、地點（最近的有名字地點，沒有就空白）、拍照時的地圖位置和朝向、
    照片、VLM（deepseek，內網）的描述：摘要、人數、值得注意的、異常、跟上一次比的變化。
  - 「跟上一次比」：同一個地點、朝向差 < match_heading_deg 的上一筆。把上一張和這一張並排成一張圖給 VLM，
    再附上一筆的摘要，叫它只講真的變了的東西。
  - 失敗也存（ok=0、error）：三天後才看得出「那次 205 沒拍到，原因是…」。
  - 巡檢（之後的階段）：每 3 小時、只在上班時間；每站原地轉四個面各拍一張；一次巡檢一筆 patrol_runs。
  - 物件記憶（objects，2026-12-10）：找過的東西在地圖哪裡、停哪裡看得到它（停車點），下次可以直接開過去。
    Jordan 2026-12-11 定的規則：審核員確認過的東西都記；分固定（fixed）和會搬動（movable）兩類，
    會搬動的超過一天沒再看到就不信；固定的一直信，直到巡檢連續 miss_limit 次在該看到的方向沒看到才標 missing。

這個檔案只有資料庫和 VLM 描述；給 agent 用的 tools 在 robot/skills/memory.py。
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from nooa import Agent, Image, strategy
from nooa.strategies import PredictStrategy

from robot.paths import project_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS patrol_runs (
    id INTEGER PRIMARY KEY,
    route TEXT NOT NULL,
    started REAL NOT NULL,
    ended REAL,
    status TEXT NOT NULL DEFAULT 'running',     -- running / done / partial / aborted / skipped
    note TEXT NOT NULL DEFAULT ''               -- 每一站的結果、跳過或中止的原因
);
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY,
    t REAL NOT NULL,
    run_id INTEGER REFERENCES patrol_runs(id),
    source TEXT NOT NULL,                       -- manual（操作員叫它記）/ patrol
    place TEXT NOT NULL DEFAULT '',             -- 最近的有名字地點；不在任何地點附近就是 ''
    x REAL, y REAL, heading_deg REAL,           -- 拍照時的地圖位置和朝向（定位壞掉時是 NULL）
    photo TEXT,                                 -- 相對 memory 目錄的路徑
    ok INTEGER NOT NULL,                        -- 1 = 有描述；0 = 沒拍到或 VLM 失敗（看 error）
    error TEXT NOT NULL DEFAULT '',
    image_ok INTEGER,                           -- VLM 說照片太暗、糊、被擋住 = 0
    summary TEXT NOT NULL DEFAULT '',
    people INTEGER,
    notable TEXT NOT NULL DEFAULT '[]',         -- JSON list
    anomalies TEXT NOT NULL DEFAULT '[]',       -- JSON list
    changes TEXT NOT NULL DEFAULT '[]',         -- JSON list（跟 prev_id 那筆比）
    prev_id INTEGER,
    note TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    objects TEXT NOT NULL DEFAULT '[]'          -- JSON list：VLM 列的英文東西名稱（巡檢發現物件用，2026-12-11）
);
CREATE INDEX IF NOT EXISTS obs_t ON observations(t);
CREATE INDEX IF NOT EXISTS obs_place ON observations(place, t);
-- 物件記憶（2026-12-10）：找過的東西記住在地圖哪裡、停哪裡看得到它，下次「帶我去找 X」可以直接開過去。
-- 一列 = 一個東西（同名、離上次位置 merge_m 內就算同一個，更新位置和時間）。
CREATE TABLE IF NOT EXISTS objects (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,                         -- 給偵測器的英文名詞（小寫），例如 red fire extinguisher
    place TEXT NOT NULL DEFAULT '',             -- 停車點最近的有名字地點；不在任何地點附近就是 ''
    x REAL NOT NULL, y REAL NOT NULL,           -- 物體在地圖上的位置
    z REAL,                                     -- 離地高度
    goal_x REAL NOT NULL, goal_y REAL NOT NULL, goal_yaw REAL NOT NULL,  -- 算過、驗證過的停車點（面向物體）
    first_seen REAL NOT NULL,
    last_seen REAL NOT NULL,                    -- 最後一次真的看到
    seen_count INTEGER NOT NULL DEFAULT 1,
    last_checked REAL NOT NULL,                 -- 最後一次去確認（看到或沒看到）
    status TEXT NOT NULL DEFAULT 'seen',        -- seen / missing（最後一次確認沒看到）
    source TEXT NOT NULL DEFAULT '',            -- go_to_object / look_for / patrol / backfill
    camera TEXT NOT NULL DEFAULT '',
    score REAL,                                 -- 偵測分數
    verified INTEGER,                           -- VLM 審核：1 通過、0 沒通過、NULL 沒審（審核之前的紀錄）
    image TEXT NOT NULL DEFAULT '',             -- 證據照片（object_images 裡的路徑）
    mobility TEXT NOT NULL DEFAULT 'movable',   -- fixed（幾週都在同一處：牆上的滅火器、門、販賣機）/ movable（不知道也算）
    seen_x REAL, seen_y REAL, seen_yaw REAL,    -- 看到它時車子在哪（停車點開不到時的備案：那裡一定開得到、看得到）
    misses INTEGER NOT NULL DEFAULT 0           -- 巡檢經過、該看到卻沒看到的連續次數（看到就歸零）
);
CREATE INDEX IF NOT EXISTS obj_name ON objects(name, last_seen);
"""


class SceneReport(BaseModel):
    image_ok: bool = Field(description="False if the NOW photo is too dark, blurred or blocked to judge the scene.")
    summary: str = Field(description="1-3 sentences in Traditional Chinese (繁體中文): what this area looks like "
                                     "NOW (room, furniture, people, state of doors / lights / screens).")
    people_count: int = Field(description="How many people are visible in the NOW photo (legs only still count).")
    notable: list[str] = Field(description="At most 5 short items in Traditional Chinese worth recording: state "
                                           "of doors, lights, screens, things on tables or the floor. Skip fixed "
                                           "decoration (walls, carpet, ceiling). Empty if nothing.")
    anomalies: list[str] = Field(description="Short items in Traditional Chinese that look wrong or need "
                                             "attention: something blocking a walkway, a spill, a fallen object, "
                                             "smoke, a door or window that looks forced, water. People sitting or "
                                             "walking normally are NOT anomalies. Empty if none.")
    changes: list[str] = Field(description="Only when a BEFORE photo is given: short items in Traditional Chinese "
                                           "on what really differs between BEFORE and NOW (people came or left, "
                                           "objects moved / appeared / disappeared, door opened, lights). Ignore "
                                           "small differences in viewpoint, exposure and colour. Empty if there is "
                                           "no BEFORE photo or nothing changed.")
    objects: list[str] = Field(default_factory=list, description=(
        "Up to 3 distinct physical things in the NOW photo that a person might later ask the robot to find or be "
        "taken to, each a short ENGLISH noun phrase with its colour, e.g. 'red fire extinguisher', 'black "
        "wheeled cart', 'cardboard box', 'blue trash can', 'potted plant', 'wall screen'. Prefer distinctive or "
        "useful things; ordinary chairs and tables only if nothing else stands out. Only things clearly visible "
        "within about 5 m, not seen through glass. Never people, walls, wall panels, floor, ceiling, lights, "
        "windows, doors, built-in planters, outlets, switches, reflections or sky. Empty if none."))


class SceneDescriber(Agent):
    """You are the inspection camera of an indoor office robot. You describe what a photo shows, factually and
    briefly, so a person can read the records days later. Say only what is visible; never guess what is outside
    the photo. The camera is at knee height and faces forward."""

    @strategy(PredictStrategy())
    async def describe(self, image: Image, place: str, heading: str, before: str) -> SceneReport:
        """`image` is the robot's camera photo at `place`, facing `heading`.
        If `before` is not empty, `image` is two photos side by side from the same spot and direction: LEFT =
        BEFORE (an earlier record, described in `before`), RIGHT = NOW. Then describe the RIGHT photo (NOW) and
        list in `changes` what differs from the LEFT one. The robot stops at slightly different spots each time,
        so the view may be shifted a little; that is not a change.
        If `before` is empty, `image` is a single photo (NOW) and `changes` is empty."""
        ...


@dataclass
class Obs:
    id: int
    t: float
    run_id: int | None
    source: str
    place: str
    x: float | None
    y: float | None
    heading_deg: float | None
    photo: str | None
    ok: bool
    error: str
    image_ok: bool | None
    summary: str
    people: int | None
    notable: list[str]
    anomalies: list[str]
    changes: list[str]
    prev_id: int | None
    note: str
    model: str
    objects: list[str] = None

    @property
    def when(self) -> str:
        return time.strftime("%m/%d %H:%M", time.localtime(self.t))


@dataclass
class ObjRec:
    id: int
    name: str
    place: str
    x: float
    y: float
    z: float | None
    goal_x: float
    goal_y: float
    goal_yaw: float
    first_seen: float
    last_seen: float
    seen_count: int
    last_checked: float
    status: str
    source: str
    camera: str
    score: float | None
    verified: bool | None
    image: str
    mobility: str = "movable"
    seen_x: float | None = None
    seen_y: float | None = None
    seen_yaw: float | None = None
    misses: int = 0

    @property
    def when(self) -> str:
        return time.strftime("%m/%d %H:%M", time.localtime(self.last_seen))


def object_trust(o: ObjRec, now: float | None = None, movable_hours: float = 24.0) -> str | None:
    """這筆紀錄能不能拿來開過去：可以就 None，不行就回傳原因（英文，原樣給模型）。
    Jordan 2026-12-11：會搬動的超過一天沒再看到就不信；固定的一直信，除非已標 missing。"""
    now = time.time() if now is None else now
    if o.status == "missing":
        return f"marked missing: the robot checked at {_hm(o.last_checked)} and did not see it there"
    if o.mobility != "fixed" and now - o.last_seen > movable_hours * 3600:
        return (f"it can be moved and was last seen {(now - o.last_seen) / 3600:.0f} h ago "
                f"(more than {movable_hours:.0f} h), so it may not be there now")
    return None


def _hm(t: float) -> str:
    return time.strftime("%m/%d %H:%M", time.localtime(t))


def object_name(name: str) -> str:
    """物件名稱正規化：小寫、去頭尾空白和標點、多個空白變一個。"""
    return " ".join(name.lower().strip(" .,;:!?").split())


def object_kind(name: str) -> str:
    """名稱的最後一個字（英文名詞片語的中心詞）：red fire extinguisher / fire extinguisher → extinguisher。
    合併同一個東西時比這個，不比整個名稱（操作員每次的說法不一樣）。"""
    words = object_name(name).split()
    return words[-1] if words else ""


def heading_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


class MemoryStore:
    """SQLite＋照片。單一程序用（UI server 或 agent），不考慮多程序同時寫。"""

    def __init__(self, root: str | Path = "runs/memory", retention_days: float = 30.0,
                 match_heading_deg: float = 30.0, match_dist_m: float = 1.0):
        self.root = project_path(root)                  # 相對路徑一律接在專案根目錄下
        self.root.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self.match_heading_deg = match_heading_deg
        self.match_dist_m = match_dist_m
        self.db = sqlite3.connect(self.root / "memory.db")
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._migrate()
        self.prune()

    @classmethod
    def from_cfg(cls, cfg: dict | None) -> "MemoryStore":
        c = cfg or {}
        return cls(c.get("dir", "runs/memory"), c.get("retention_days", 30), c.get("match_heading_deg", 30),
                   c.get("match_dist_m", 1.0))

    def close(self) -> None:
        self.db.close()

    # 舊資料庫（2026-12-10 開的 objects 表）缺的欄位：補上（CREATE TABLE IF NOT EXISTS 不會改舊表）
    _OBJECT_COLUMNS = {"mobility": "TEXT NOT NULL DEFAULT 'movable'", "seen_x": "REAL", "seen_y": "REAL",
                       "seen_yaw": "REAL", "misses": "INTEGER NOT NULL DEFAULT 0"}

    def _migrate(self) -> None:
        for table, cols in (("objects", self._OBJECT_COLUMNS),
                            ("observations", {"objects": "TEXT NOT NULL DEFAULT '[]'"})):
            have = {r["name"] for r in self.db.execute(f"PRAGMA table_info({table})")}
            for col, decl in cols.items():
                if col not in have:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
        self.db.commit()

    # ── 照片位置 ─────────────────────────────────────────────────
    def photo_path(self, t: float, place: str, heading_deg: float | None, camera: str = "") -> Path:
        """新照片要存的位置（runs/memory/2026-12-03/20261203_140501_meeting_204_h-90.jpg；指定相機時
        …_h0_left.jpg，三顆同一秒拍、定位壞掉沒有朝向時才不會蓋掉彼此）。"""
        lt = time.localtime(t)
        h = "" if heading_deg is None else f"_h{round(heading_deg):d}"
        c = f"_{camera}" if camera else ""
        p = (self.root / time.strftime("%Y-%m-%d", lt)
             / f"{time.strftime('%Y%m%d_%H%M%S', lt)}_{place or 'spot'}{h}{c}.jpg")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def abs_photo(self, o: Obs) -> Path | None:
        return self.root / o.photo if o.photo else None

    # ── 寫入 ─────────────────────────────────────────────────────
    def add(self, *, t: float, source: str, place: str = "", x=None, y=None, heading_deg=None,
            photo: Path | None = None, report: SceneReport | None = None, error: str = "",
            prev_id: int | None = None, run_id: int | None = None, note: str = "", model: str = "") -> int:
        rel = str(Path(photo).resolve().relative_to(self.root.resolve())) if photo else None
        r = report
        cur = self.db.execute(
            "INSERT INTO observations (t, run_id, source, place, x, y, heading_deg, photo, ok, error, image_ok, "
            "summary, people, notable, anomalies, changes, prev_id, note, model, objects) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (t, run_id, source, place or "", x, y, heading_deg, rel, int(r is not None and not error), error,
             None if r is None else int(r.image_ok), r.summary if r else "", r.people_count if r else None,
             json.dumps(r.notable if r else [], ensure_ascii=False),
             json.dumps(r.anomalies if r else [], ensure_ascii=False),
             json.dumps(r.changes if r else [], ensure_ascii=False), prev_id, note, model,
             json.dumps(r.objects if r else [], ensure_ascii=False)))
        self.db.commit()
        self.prune()
        return cur.lastrowid

    def start_run(self, route: str, t: float | None = None) -> int:
        cur = self.db.execute("INSERT INTO patrol_runs (route, started) VALUES (?, ?)", (route, t or time.time()))
        self.db.commit()
        return cur.lastrowid

    def end_run(self, run_id: int, status: str, note: str = "", t: float | None = None) -> None:
        self.db.execute("UPDATE patrol_runs SET ended = ?, status = ?, note = ? WHERE id = ?",
                        (t or time.time(), status, note, run_id))
        self.db.commit()

    # ── 物件記憶 ─────────────────────────────────────────────────
    def remember_object(self, *, name: str, x: float, y: float, goal: tuple[float, float, float], z=None,
                        place: str = "", t: float | None = None, source: str = "", camera: str = "",
                        score: float | None = None, verified: bool | None = None, image: str = "",
                        mobility: str | None = None, seen: tuple[float, float, float] | None = None,
                        merge_m: float = 0.5) -> int:
        """看到一個東西：同一種（名稱最後一個字相同）、離上次位置 merge_m 內就更新那一列，否則新增。回傳 id。
        merge_m 0.5：同一個滅火器隔兩小時兩次量到的位置差 0.14 m；兩張咖啡桌相距 3.5 m（2026-12-11 MIC 紀錄）。
        名稱留第一次的；mobility 用這次的（None = 不改，新的一列就是 movable）；seen = 看到時車子的 (x, y, yaw)。"""
        t = t or time.time()
        n = object_name(name)
        gx, gy, gyaw = goal
        sx, sy, syaw = seen or (None, None, None)
        v = None if verified is None else int(verified)
        if mobility not in (None, "fixed", "movable"):
            raise ValueError(f"mobility must be fixed or movable, not {mobility!r}")
        for r in self.db.execute("SELECT * FROM objects ORDER BY last_seen DESC"):
            if object_kind(r["name"]) == object_kind(n) and math.dist((r["x"], r["y"]), (x, y)) <= merge_m:
                self.db.execute(
                    "UPDATE objects SET place = ?, x = ?, y = ?, z = ?, goal_x = ?, goal_y = ?, goal_yaw = ?, "
                    "last_seen = ?, seen_count = seen_count + 1, last_checked = ?, status = 'seen', source = ?, "
                    "camera = ?, score = ?, verified = ?, image = ?, mobility = COALESCE(?, mobility), "
                    "seen_x = COALESCE(?, seen_x), seen_y = COALESCE(?, seen_y), seen_yaw = COALESCE(?, seen_yaw), "
                    "misses = 0 WHERE id = ?",
                    (place or "", x, y, z, gx, gy, gyaw, t, t, source, camera, score, v, image, mobility,
                     sx, sy, syaw, r["id"]))
                self.db.commit()
                return r["id"]
        cur = self.db.execute(
            "INSERT INTO objects (name, place, x, y, z, goal_x, goal_y, goal_yaw, first_seen, last_seen, "
            "last_checked, source, camera, score, verified, image, mobility, seen_x, seen_y, seen_yaw) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (n, place or "", x, y, z, gx, gy, gyaw, t, t, t, source, camera, score, v, image,
             mobility or "movable", sx, sy, syaw))
        self.db.commit()
        return cur.lastrowid

    def object_seen_again(self, obj_id: int, t: float | None = None, image: str = "") -> None:
        """巡檢經過、在該看到的方向看到了：只更新時間（位置照舊，巡檢照片沒有深度），miss 歸零。"""
        t = t or time.time()
        self.db.execute("UPDATE objects SET last_seen = ?, last_checked = ?, seen_count = seen_count + 1, "
                        "status = 'seen', misses = 0, image = CASE WHEN ? != '' THEN ? ELSE image END WHERE id = ?",
                        (t, t, image, image, obj_id))
        self.db.commit()

    def object_missed(self, obj_id: int, limit: int, t: float | None = None) -> str:
        """巡檢經過、該看到卻沒看到：misses + 1，到 limit 就標 missing。回傳新的 status。"""
        t = t or time.time()
        self.db.execute("UPDATE objects SET misses = misses + 1, last_checked = ?, "
                        "status = CASE WHEN misses + 1 >= ? THEN 'missing' ELSE status END WHERE id = ?",
                        (t, limit, obj_id))
        self.db.commit()
        return self.db.execute("SELECT status FROM objects WHERE id = ?", (obj_id,)).fetchone()["status"]

    def mark_object_missing(self, obj_id: int, t: float | None = None) -> None:
        """去確認時沒看到：標 missing（last_seen 不動，還是最後真的看到的時間）。"""
        self.db.execute("UPDATE objects SET status = 'missing', last_checked = ? WHERE id = ?",
                        (t or time.time(), obj_id))
        self.db.commit()

    @staticmethod
    def _objrec(row: sqlite3.Row) -> ObjRec:
        d = dict(row)
        d["verified"] = None if d["verified"] is None else bool(d["verified"])
        return ObjRec(**d)

    def get_object(self, obj_id: int) -> ObjRec | None:
        row = self.db.execute("SELECT * FROM objects WHERE id = ?", (obj_id,)).fetchone()
        return self._objrec(row) if row else None

    def objects(self, keyword: str = "", since: float | None = None, include_missing: bool = False) -> list[ObjRec]:
        """已知的東西，最近看到的在前。keyword：名稱裡有這個字（英文，不分大小寫）。"""
        sql, args = "SELECT * FROM objects WHERE 1 = 1", []
        if keyword:
            sql += " AND name LIKE ?"
            args.append(f"%{object_name(keyword)}%")
        if since is not None:
            sql += " AND last_seen >= ?"
            args.append(since)
        if not include_missing:
            sql += " AND status != 'missing'"
        return [self._objrec(r) for r in self.db.execute(sql + " ORDER BY last_seen DESC", args)]

    # ── 讀取 ─────────────────────────────────────────────────────
    @staticmethod
    def _obs(row: sqlite3.Row) -> Obs:
        d = dict(row)
        for k in ("notable", "anomalies", "changes", "objects"):
            d[k] = json.loads(d.get(k) or "[]")
        d["ok"] = bool(d["ok"])
        d["image_ok"] = None if d["image_ok"] is None else bool(d["image_ok"])
        return Obs(**d)

    def get(self, obs_id: int) -> Obs | None:
        row = self.db.execute("SELECT * FROM observations WHERE id = ?", (obs_id,)).fetchone()
        return self._obs(row) if row else None

    def previous(self, place: str, x, y, heading_deg, before_t: float) -> Obs | None:
        """同一個地點（有名字就比名字，沒有就比距離）、朝向相近的上一筆成功紀錄。"""
        if heading_deg is None:
            return None
        if place:
            rows = self.db.execute("SELECT * FROM observations WHERE ok = 1 AND place = ? AND t < ? "
                                   "AND heading_deg IS NOT NULL ORDER BY t DESC LIMIT 200", (place, before_t))
        else:
            if x is None or y is None:
                return None
            rows = self.db.execute("SELECT * FROM observations WHERE ok = 1 AND place = '' AND t < ? AND x IS NOT "
                                   "NULL AND heading_deg IS NOT NULL ORDER BY t DESC LIMIT 500", (before_t,))
        for row in rows:
            o = self._obs(row)
            if heading_diff(o.heading_deg, heading_deg) > self.match_heading_deg:
                continue
            if not place and math.dist((o.x, o.y), (x, y)) > self.match_dist_m:
                continue
            if o.photo and not (self.root / o.photo).exists():
                continue
            return o
        return None

    def query(self, since: float, until: float | None = None, place: str = "", keyword: str = "") -> list[Obs]:
        sql, args = "SELECT * FROM observations WHERE t >= ? AND t <= ?", [since, until or time.time() + 1]
        if place:
            sql += " AND place = ?"
            args.append(place)
        if keyword:
            sql += (" AND (summary LIKE ? OR notable LIKE ? OR anomalies LIKE ? OR changes LIKE ? OR note LIKE ? "
                    "OR place LIKE ?)")
            args += [f"%{keyword}%"] * 6
        return [self._obs(r) for r in self.db.execute(sql + " ORDER BY t", args)]

    def runs(self, since: float, until: float | None = None) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM patrol_runs WHERE started >= ? AND started <= ? ORDER BY started",
            (since, until or time.time() + 1))]

    def patrol_runs(self) -> list[dict]:
        """所有巡檢趟次，新的在前（list_patrol_runs、recall_patrol 用）。每趟除了 patrol_runs 的欄位，再加上：
          day_no         當天第幾次（照開始時間排；每一趟都算，包括一張照片都沒拍到的）
          photos         拍了幾張（包括描述失敗的）       described  有描述的張數
          anomaly_photos 有異常的張數                    by_place   每個地點幾張（照第一次拍的順序）"""
        runs = [dict(r) for r in self.db.execute("SELECT * FROM patrol_runs ORDER BY started, id")]
        per_day: dict[str, int] = {}
        for r in runs:
            day = time.strftime("%Y%m%d", time.localtime(r["started"]))
            per_day[day] = per_day.get(day, 0) + 1
            r["day_no"] = per_day[day]
        stats = {row["run_id"]: row for row in self.db.execute(
            "SELECT run_id, count(*) AS n, sum(ok) AS ok, sum(json_array_length(anomalies) > 0) AS an "
            "FROM observations WHERE run_id IS NOT NULL GROUP BY run_id")}
        places: dict[int, dict[str, int]] = {}
        for row in self.db.execute("SELECT run_id, place, count(*) AS n FROM observations WHERE run_id IS NOT NULL "
                                   "GROUP BY run_id, place ORDER BY run_id, min(t)"):
            places.setdefault(row["run_id"], {})[row["place"] or "unnamed spot"] = row["n"]
        for r in runs:
            st = stats.get(r["id"])
            r["photos"] = st["n"] if st else 0
            r["described"] = (st["ok"] or 0) if st else 0
            r["anomaly_photos"] = (st["an"] or 0) if st else 0
            r["by_place"] = places.get(r["id"], {})
        return runs[::-1]

    def run_obs(self, run_ids) -> list[Obs]:
        """這幾趟巡檢拍的所有照片紀錄（照時間排）。"""
        ids = list(run_ids)
        if not ids:
            return []
        q = ",".join("?" * len(ids))
        return [self._obs(r) for r in self.db.execute(
            f"SELECT * FROM observations WHERE run_id IN ({q}) ORDER BY t", ids)]

    # ── 保存期限 ─────────────────────────────────────────────────
    def prune(self, now: float | None = None) -> int:
        """刪掉超過 retention_days 的紀錄和照片。回傳刪了幾筆。"""
        cutoff = (now or time.time()) - self.retention_days * 86400
        old = self.db.execute("SELECT id, photo FROM observations WHERE t < ?", (cutoff,)).fetchall()
        for r in old:
            if r["photo"]:
                (self.root / r["photo"]).unlink(missing_ok=True)
        if old:
            self.db.execute("DELETE FROM observations WHERE t < ?", (cutoff,))
        self.db.execute("DELETE FROM patrol_runs WHERE started < ?", (cutoff,))
        self.db.execute("DELETE FROM objects WHERE last_seen < ?", (cutoff,))   # 照片在 object_images，不歸這裡刪
        self.db.commit()
        for d in self.root.iterdir():                   # 空的日期資料夾
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        return len(old)


def side_by_side(before: Path, now: Path, out: Path, before_label: str, now_label: str, width: int = 960) -> Path:
    """上一張（左）和這一張（右）並排成一張，上面標 BEFORE / NOW（NOOA 一次只附一張圖最穩）。"""
    from PIL import Image as PImage, ImageDraw, ImageFont
    from robot.photo import tolerate_truncated
    ims = []
    with tolerate_truncated():                   # 舊照片可能截斷：照樣並排（只在這裡容忍，見 robot/photo.py）
        for p in (before, now):
            im = PImage.open(p).convert("RGB")
            ims.append(im.resize((width, round(im.height * width / im.width))))
    bar = max(28, width // 24)
    h = max(i.height for i in ims)
    canvas = PImage.new("RGB", (width * 2 + 8, h + bar), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=bar - 8)
    except TypeError:
        font = ImageFont.load_default()
    for i, (im, label) in enumerate(zip(ims, (before_label, now_label))):
        x = i * (width + 8)
        canvas.paste(im, (x, bar))
        d.text((x + 8, 3), label, fill=(0, 0, 0), font=font)
    canvas.save(out, quality=88)
    return out

"""記憶問答實測：用 MIC 記憶的複本離線跑 NOOA agent，回答 runs/eval_memory_qa/questions.yaml 的題目（2026-12-10）。

目的：在決定要不要做「空間語意記憶」之前，先量現有記憶（VLM 結構化描述＋SQLite＋recall 的 LIKE 關鍵字）能答到
什麼程度，錯的時候錯在哪一層：(a) 描述沒寫到／寫錯、(b) 描述有但 recall 沒撈到、(c) 撈到了模型還是答錯。

怎麼跑（完全離線，不連 rosbridge、不 ssh MIC；規劃模型照常用 .nooa/llm_config.yaml 的 deepseek）：
  1. 記憶路徑固定在專案的 runs/memory（robot/paths.py），所以照 e2e_schedule_patrol.py 的做法把 robot/、frontend/、
     .nooa/llm_config.yaml 複製到暫存資料夾，再把記憶複本 runs/eval_memory_qa/mic_memory_20261210/ 整份複製到
     那份的 runs/memory/，從那份啟動 worker（子程序，PYTHONPATH=複本）。原本的複本和專案的 runs/memory 都不碰，
     跑完比對 memory.db 的 sha1 確認沒被改。
  2. worker 用 OfflineBackend（robot/offline_backend.py）：只有 recall、list_patrol_runs、recall_patrol 和排程工具。
  3.「現在」固定成題庫的 now（2026-12-10 09:40，台北）：worker 在記憶體裡把 robot.memory 和 robot.skills.memory
     兩個模組的 `time` 換成一個 time.time() 回傳固定值的替身（monkeypatch，不改任何檔案，也不改複本的檔案）；
     子程序的 TZ=Asia/Taipei。agent 紀錄（runs/agent 的檔名）、模型逾時用的是真的時間，不受影響。
  4. 每題一個新的 RobotSkills＋RobotAgent（沒有前面幾題的對話），依序跑。單題逾時或出錯就記下來，繼續下一題。
  5. 為了知道 recall 撈到哪些紀錄（工具回傳的文字裡沒有紀錄 id），worker 包了 MemoryStore.query／run_obs 和
     skills.memory._pick_lines／_photo_obs，記下每次工具呼叫「符合條件的 id」「列給模型看的 id」「附給模型的照片 id」。

結果：runs/eval_memory_qa/results_<時間>/
  QXX.json        每題：agent 回答、每一步的工具和參數、工具回傳原文、撈到的 id、evidence 有沒有被撈到、evidence 那幾筆的描述
  results.jsonl   每題一行摘要
  answers.md      評分用的工作表（自動產生；評分和分層寫在 report.md）
  run.log         worker 的輸出；integrity.txt  記憶複本／專案 runs/memory 沒被改的檢查
  agent_jsonl/    agent 自己的紀錄（跟 runs/agent 同格式）

執行：uv run python -m robot.test.eval_memory_qa              # 全部（deepseek 每步 8～170 s，整份約 1 小時，請放背景）
      uv run python -m robot.test.eval_memory_qa Q03 Q07      # 只跑幾題
      uv run python -m robot.test.eval_memory_qa --prefix 根據巡檢記憶， Q13   # 每題前面加一句（結果資料夾加 _prefix）
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
import types
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "runs" / "eval_memory_qa"
SRC_MEM = EVAL / "mic_memory_20261210"                       # MIC 記憶複本（唯讀）
QFILE = EVAL / "questions.yaml"
COPY = Path(tempfile.gettempdir()) / "nooa_eval_memory_qa"   # 專案的複本：worker 從這裡跑
TZ = "Asia/Taipei"
PER_QUESTION_S = 1800                                        # 單題上限（每步上限是 perceptor.yaml 的 decide_timeout_s）
MEMORY_TOOLS = ("recall", "recall_patrol", "list_patrol_runs")


def _sha1(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest() if p.exists() else "(missing)"


def load_questions(only: list[str], qfile: Path = QFILE) -> tuple[str, list[dict]]:
    data = yaml.safe_load(Path(qfile).read_text())
    qs = data["questions"]
    if only:
        want = {o.upper() if o.upper().startswith("Q") else f"Q{int(o):02d}" for o in only}
        qs = [q for q in qs if q["id"] in want]
    return data["now"], qs


# ═══════════════════════════ driver（在專案裡跑） ═══════════════════════════
def make_copy() -> None:
    """robot/、frontend/、.nooa/llm_config.yaml 複製一份（不帶 runs/、快取），記憶複本放進複本的 runs/memory/。"""
    shutil.rmtree(COPY, ignore_errors=True)
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "runs")
    for d in ("robot", "frontend"):
        shutil.copytree(ROOT / d, COPY / d, ignore=skip)
    (COPY / ".nooa").mkdir()
    shutil.copy2(ROOT / ".nooa" / "llm_config.yaml", COPY / ".nooa" / "llm_config.yaml")
    shutil.copytree(SRC_MEM, COPY / "runs" / "memory")


def driver(only: list[str], prefix: str = "") -> int:
    os.environ["TZ"] = TZ
    time.tzset()
    now, qs = load_questions(only)
    if not qs:
        print(f"沒有符合的題目：{only}")
        return 2
    out = EVAL / f"results_{datetime.now():%Y%m%d_%H%M%S}{'_prefix' if prefix else ''}"
    out.mkdir(parents=True)
    guarded = [SRC_MEM / "memory.db", ROOT / "runs" / "memory" / "memory.db"]
    before = {p: (_sha1(p), p.stat().st_mtime if p.exists() else None) for p in guarded}
    print(f"複製專案到 {COPY}（含記憶複本 {SRC_MEM.name}）…", flush=True)
    make_copy()
    env = {**os.environ, "PYTHONPATH": str(COPY), "TZ": TZ,
           "DEEPSEEK_KEY": os.environ.get("DEEPSEEK_KEY", "not-needed"), "PYTHONUNBUFFERED": "1"}
    cmd = [sys.executable, "-m", "robot.test.eval_memory_qa", "--worker", "--out", str(out), "--qfile", str(QFILE),
           "--prefix", prefix, *[q["id"] for q in qs]]
    print(f"{len(qs)} 題，now = {now}（{TZ}），結果寫到 {out}", flush=True)
    with open(out / "run.log", "w") as log:
        p = subprocess.Popen(cmd, cwd=COPY, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        rc = p.wait()
    after = {p: (_sha1(p), p.stat().st_mtime if p.exists() else None) for p in guarded}
    lines = []
    for p in guarded:
        same = before[p] == after[p]
        lines.append(f"{'OK ' if same else 'CHANGED!'} {p.relative_to(ROOT)} sha1 {before[p][0]} → {after[p][0]}")
    (out / "integrity.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    write_answers(out, now, qs)
    print(f"worker 結束碼 {rc}；評分工作表：{out / 'answers.md'}")
    return rc


def write_answers(out: Path, now: str, qs: list[dict]) -> None:
    """每題一段：題目、標準答案、agent 回答、工具呼叫、evidence 有沒有被撈到、evidence 那幾筆的描述。"""
    md = [f"# 記憶問答評分工作表（now = {now}，自動產生）", ""]
    rows = []
    for q in qs:
        f = out / f"{q['id']}.json"
        if not f.exists():
            md += [f"## {q['id']} — 沒有結果檔（worker 沒跑到）", ""]
            rows.append((q["id"], "missing", "", ""))
            continue
        r = json.loads(f.read_text())
        hit = r["evidence_hit"]
        rows.append((q["id"], r["status"], f"{r['seconds']:.0f}s",
                     f"{sum(hit.values())}/{len(hit)}" if hit else "-"))
        md += [f"## {q['id']}（{q['type']}）{q['q']}", "",
               f"- **標準答案**：{q['truth']}", f"- **出題猜測**：{q['guess']}",
               f"- **狀態**：{r['status']}，{r['seconds']:.0f} s，{len(r['steps'])} 步", "",
               "**agent 回答**：", "", "> " + (r["answer"] or "(無)").replace("\n", "\n> "), "", "**工具呼叫**：", ""]
        for s in r["steps"]:
            if s["skill"] in ("finish", "ask_operator"):
                continue
            ids = s.get("shown_ids")
            md.append(f"- 第 {s['step']} 步 `{s['skill']}` {json.dumps(s['args'], ensure_ascii=False)}"
                      f"（想了 {s.get('decide_s')} s，{'ok' if s['ok'] else 'FAIL'}）"
                      + (f"：符合 {len(s.get('matched_ids') or [])} 筆、列給模型 {len(ids)} 筆、"
                         f"附照片 {s.get('photo_ids')}" if ids is not None else ""))
        if hit:
            md += ["", "**evidence 有沒有被撈到（列給模型的 id）**：" + "、".join(
                f"#{k} {'✓' if v else '✗'}" for k, v in hit.items())]
        if r["evidence"]:
            md += ["", "| id | 時間 | 地點 | 朝向 | 人 | summary | notable | anomalies | changes |",
                   "|---|---|---|---|---|---|---|---|---|"]
            for e in r["evidence"]:
                md.append("| " + " | ".join(str(x).replace("|", "/").replace("\n", " ") for x in (
                    e["id"], e["when"], e["place"], e["heading"], e["people"], e["summary"],
                    "；".join(e["notable"]), "；".join(e["anomalies"]), "；".join(e["changes"]))) + " |")
        md.append("")
    head = ["| 題 | 狀態 | 時間 | evidence 撈到 |", "|---|---|---|---|"] + [f"| {a} | {b} | {c} | {d} |"
                                                                       for a, b, c, d in rows]
    md[2:2] = head + [""]
    (out / "answers.md").write_text("\n".join(md) + "\n")


# ═══════════════════════════ worker（在複本裡跑） ═══════════════════════════
CAP: dict = {}


def freeze_time(now_ts: float) -> None:
    """robot.memory 和 robot.skills.memory 的 time.time() 改成固定的「現在」；localtime/strftime 等照用真的。"""
    import robot.memory as mem
    import robot.skills.memory as skmem
    fake = types.SimpleNamespace(**{k: getattr(time, k) for k in dir(time) if not k.startswith("_")})
    fake.time = lambda: now_ts
    mem.time = fake
    skmem.time = fake


def install_capture() -> None:
    """記下每次工具呼叫撈到哪些紀錄 id（工具回傳的文字裡沒有 id）。"""
    import robot.memory as mem
    import robot.skills.memory as skmem
    q0, ro0, pick0, photo0 = mem.MemoryStore.query, mem.MemoryStore.run_obs, skmem._pick_lines, skmem._photo_obs

    def query(self, *a, **kw):
        r = q0(self, *a, **kw)
        CAP["matched_ids"] = [o.id for o in r]
        return r

    def run_obs(self, ids):
        r = ro0(self, ids)
        CAP["matched_ids"] = CAP["shown_ids"] = [o.id for o in r]
        return r

    def pick(obs):
        r = pick0(obs)
        CAP["shown_ids"] = [o.id for o in r]
        return r

    def photo_obs(obs, s):
        r = photo0(obs, s)
        CAP.setdefault("photo_ids", [o.id for o in r])
        return r

    mem.MemoryStore.query, mem.MemoryStore.run_obs = query, run_obs
    skmem._pick_lines, skmem._photo_obs = pick, photo_obs


def evidence_rows(db: sqlite3.Connection, ids: list[int]) -> list[dict]:
    out = []
    for i in ids:
        r = db.execute("SELECT * FROM observations WHERE id = ?", (i,)).fetchone()
        if r is None:
            out.append({"id": i, "missing": True, "when": "", "place": "", "heading": "", "people": "", "summary": "",
                        "notable": [], "anomalies": [], "changes": []})
            continue
        out.append({"id": i, "when": time.strftime("%m/%d %H:%M", time.localtime(r["t"])), "place": r["place"],
                    "heading": None if r["heading_deg"] is None else round(r["heading_deg"]), "note": r["note"],
                    "run_id": r["run_id"], "people": r["people"], "summary": r["summary"],
                    "notable": json.loads(r["notable"]), "anomalies": json.loads(r["anomalies"]),
                    "changes": json.loads(r["changes"]), "prev_id": r["prev_id"], "photo": r["photo"]})
    return out


async def worker(out: Path, ids: list[str], qfile: Path, prefix: str = "") -> int:
    import robot
    assert Path(robot.__file__).resolve().is_relative_to(COPY.resolve()), f"worker 應該從複本跑：{robot.__file__}"
    from nooa.unifiedllm import get_llm_client
    from robot.agent import RobotAgent, LlmPlanner
    from robot.offline_backend import OfflineBackend
    from robot.paths import ROOT as COPY_ROOT
    from robot.skills import RobotSkills

    now, qs = load_questions(ids, qfile)                            # 題庫在原專案（複本沒有 runs/eval_memory_qa）
    now_ts = datetime.strptime(now, "%Y-%m-%d %H:%M").timestamp()   # TZ=Asia/Taipei（driver 設的）
    freeze_time(now_ts)
    install_capture()
    llm = get_llm_client("deepseek")
    mem_dir = COPY_ROOT / "runs" / "memory"
    db = sqlite3.connect(f"file:{mem_dir / 'memory.db'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    print(f"[worker] 複本 {COPY_ROOT}；記憶 {mem_dir}："
          f"{db.execute('SELECT count(*) FROM observations').fetchone()[0]} 筆、"
          f"{db.execute('SELECT count(*) FROM patrol_runs').fetchone()[0]} 趟；"
          f"now = {time.strftime('%Y-%m-%d %H:%M %Z', time.localtime(now_ts))}", flush=True)
    (out / "agent_jsonl").mkdir(exist_ok=True)
    summary = open(out / "results.jsonl", "a")
    for n, q in enumerate(qs, 1):
        print(f"\n[{n}/{len(qs)}] {q['id']} {q['q']}", flush=True)
        logs: list[str] = []
        be = OfflineBackend()
        sk = RobotSkills(be, llm, log=lambda *a: logs.append(" ".join(map(str, a))))
        cfg = {**(be.cfg.get("operator") or {}), "log_dir": str(out / "agent_jsonl")}
        ag = RobotAgent(sk, LlmPlanner(llm), cfg, log=lambda *a: logs.append(" ".join(map(str, a))))
        calls: list[dict] = []
        orig_call = sk.call

        async def call(name, args, _orig=orig_call, _calls=calls):
            CAP.clear()
            try:
                return await _orig(name, args)
            finally:
                _calls.append({"tool": name, "args": args, **{k: list(v) for k, v in CAP.items()}})
        sk.call = call
        events: list[dict] = []
        ag.on_event = events.append
        t0 = time.monotonic()
        status, answer, steps, err = "error", "", [], ""
        try:
            r = await asyncio.wait_for(ag.handle(prefix + q["q"]), PER_QUESTION_S)
            status, answer, steps = r.status, r.message, [s.model_dump() for s in r.steps]
        except asyncio.TimeoutError:
            status, err = "timeout", f"沒在 {PER_QUESTION_S} s 內答完"
        except Exception as e:
            status, err = "error", traceback.format_exc()
        finally:
            store = getattr(sk.skills.get("memory"), "_store", None) if hasattr(sk, "skills") else None
            if store is not None:
                store.close()
        secs = time.monotonic() - t0
        # 每一步對上它的工具呼叫（被擋下的步驟沒有呼叫工具）
        it = iter(calls)
        for s in steps:
            if s["skill"] in ("finish", "ask_operator") or s["result"].startswith("REJECTED"):
                continue
            c = next(it, None)
            if c is not None:
                s.update({k: c[k] for k in ("matched_ids", "shown_ids", "photo_ids") if k in c})
        if not steps and calls:                                      # 逾時：至少留下已經做的工具呼叫
            steps = [{"step": i + 1, "skill": c["tool"], "args": c["args"], "result": "(timeout: result not kept)",
                      "ok": None, "reason": "", **c} for i, c in enumerate(calls)]
        shown = {i for s in steps for i in (s.get("shown_ids") or [])}
        rec = {**{k: q.get(k) for k in ("id", "type", "q", "truth", "guess", "confirm")}, "now": now,
               "asked": prefix + q["q"], "status": status, "answer": answer, "error": err, "seconds": round(secs, 1), "steps": steps,
               "tool_images": [e.get("images") for e in events if e.get("type") == "tool_end"],
               "evidence_ids": q.get("evidence") or [],
               "evidence_hit": {str(i): i in shown for i in q.get("evidence") or []},
               "evidence": evidence_rows(db, q.get("evidence") or []), "log": logs}
        (out / f"{q['id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
        summary.write(json.dumps({k: rec[k] for k in ("id", "status", "seconds", "answer", "evidence_hit")}
                                 | {"tools": [(s["skill"], s["args"]) for s in steps]}, ensure_ascii=False) + "\n")
        summary.flush()
        for s in steps:
            if s["skill"] not in ("finish", "ask_operator"):
                print(f"    · {s['skill']} {json.dumps(s['args'], ensure_ascii=False)}（想了 {s.get('decide_s')} s）"
                      + (f" → 列 {len(s['shown_ids'])} 筆" if s.get("shown_ids") is not None else ""), flush=True)
        print(f"  ◀ [{status}] {secs:.0f} s：{(answer or err)[:300]}", flush=True)
    summary.close()
    db.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", help="題號，例如 Q03 或 3；不給 = 全部")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    ap.add_argument("--qfile", help=argparse.SUPPRESS)
    ap.add_argument("--prefix", default="", help="每題前面加的話（例如「根據巡檢記憶，」），測「有叫它查記憶」時答得如何")
    a = ap.parse_args()
    if a.worker:
        return asyncio.run(worker(Path(a.out), a.ids, Path(a.qfile), a.prefix))
    return driver(a.ids, a.prefix)


if __name__ == "__main__":
    sys.exit(main())

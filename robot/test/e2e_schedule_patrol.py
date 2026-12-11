"""端到端：真的 UI server（frontend/server.py）＋ 假車（相機用真車照片）＋ 真的 DeepSeek（2026-12-03）。

像操作員在網頁上打字一樣跑完整流程：
  1. 「每天 HH:MM 執行巡檢 inspection」（HH:MM = 兩三分鐘後）→ agent 用 schedule_task 存排程
  2. 不做任何事，等排程到點 → server 自己觸發「執行巡檢」→ patrol：照 perceptor.yaml 的路線每站拍照（現在是三顆相機、不轉向）、
     DeepSeek 描述、存進記憶 → 回家
  3. 「執行巡檢」再跑一趟 → 每張都跟上一趟同地點同方向那張比（假車每次拍同一張照片：應該說沒變化）
  4. 「給我今天的巡檢紀錄，整理一下」→ recall
檢查：排程那次 done、兩趟巡檢 done、每張都有描述、方向對（張數和方向照 perceptor.yaml 的路線算）、第二趟都有比較、車子真的到過每一站並回家。
server 會把記憶、排程、agent 紀錄寫在「它自己那份專案」的 runs/ 底下（robot/paths.py，沒有參數可以改），所以這裡把
robot/、frontend/、.nooa/ 複製到暫存目錄，從那份啟動 server：測試的資料全在那份的 runs/，不碰真的 runs/
（2026-12-03 第一次跑時，測試的排程寫進了真的 runs/schedules.db，已刪）。跑完那份留著（路徑最後會印），下次跑前清掉。
執行：uv run python -m robot.test.e2e_schedule_patrol      （約 5～10 分鐘，大部分在等排程和 DeepSeek）
"""
import asyncio
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import websockets
import yaml

from robot.fake_rosbridge import serve

ROOT = Path(__file__).resolve().parents[2]
COPY = Path(tempfile.gettempdir()) / "nooa_e2e_schedule_patrol"        # 專案的複本：server 從這裡跑
STATE = COPY / "runs"                                                   # 複本自己的 runs/（記憶、排程、agent 紀錄）
LOG = COPY / "server.log"
PHOTO = Path(__file__).parent / "data" / "front_view.jpg"
FAKE_PORT, UI_PORT = 9230, 8799
CFG = yaml.safe_load((ROOT / "robot" / "perceptor.yaml").read_text())
ROUTE = CFG["patrols"]["inspection"]
PLACES = CFG["places"]
CAMS = ROUTE.get("cameras") or [None]          # 2026-12-09：咖啡廳路線三顆相機、不轉向
VIEWS = int(ROUTE.get("views", 4))


def _cam_yaw(cam) -> float:
    if cam is None:
        return 0.0
    m = CFG["camera_profiles"][CFG["cameras"][cam]].get("color_mount") or []
    return float(m[4]) if len(m) >= 5 else 0.0


# 每站應該拍到的朝向（相對該站的車頭朝向）：每個方向 × 每顆相機
EXPECT = sorted(round(((k * 360 / VIEWS + _cam_yaw(c) + 180) % 360) - 180) for k in range(VIEWS) for c in CAMS)
PER_RUN = len(ROUTE["stops"]) * len(EXPECT)

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  {'✅' if ok else '❌'} {what}")
    if not ok:
        failures.append(what)


class UI:
    """網頁 UI 的替身：連 /ws、送指令、收事件。"""

    def __init__(self):
        self.msgs: list[dict] = []
        self.ws = None

    async def run(self):
        async with websockets.connect(f"ws://127.0.0.1:{UI_PORT}/ws", max_size=None) as ws:
            self.ws = ws
            async for raw in ws:
                m = json.loads(raw)
                if m.get("type") in ("frame", "yolo", "robot", "dino"):
                    continue
                m["_rx"] = time.time()
                self.msgs.append(m)
                t = m.get("type")
                if t == "user":
                    print(f"  ▶ {'[排程 ' + m['source'] + '] ' if m.get('source') else ''}{m['text']}")
                elif t == "agent" and m.get("kind") in ("tool_start", "tool_end"):
                    if m["kind"] == "tool_start":
                        print(f"    · {m['tool']} {m.get('args') or ''}")
                    else:
                        print(f"    · {m['tool']} → {'ok' if m['ok'] else 'ERROR'} ({m['seconds']} s)")
                elif t == "result":
                    print(f"  ◀ [{m['status']}] {m['message'][:400]}")
                elif t == "log" and any(k in m["text"] for k in ("[schedule]", "[patrol]")):
                    print(f"    {m['text']}")

    async def wait(self, pred, timeout: float, after: float = 0.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            for m in self.msgs:
                if m["_rx"] >= after and pred(m):
                    return m
            await asyncio.sleep(0.2)
        return None

    async def say(self, text: str, timeout: float = 600) -> dict | None:
        t = time.time()
        await self.ws.send(json.dumps({"type": "prompt", "text": text}))
        return await self.wait(lambda m: m.get("type") == "result", timeout, after=t)


async def track(fake, out: list):
    """記下假車的位置和朝向（每 0.1 s），事後看有沒有真的到每一站。"""
    while True:
        out.append((time.time(), fake.x, fake.y, fake.yaw))
        await asyncio.sleep(0.1)


def reached(path, place: str, tol: float = 0.3) -> bool:
    p = PLACES[place]
    return any(math.dist((x, y), (p["x"], p["y"])) <= tol for _, x, y, _ in path)


def make_copy() -> None:
    """robot/、frontend/、.nooa/llm_config.yaml 複製一份（不帶 runs/、快取）。"""
    shutil.rmtree(COPY, ignore_errors=True)
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "runs")
    for d in ("robot", "frontend"):
        shutil.copytree(ROOT / d, COPY / d, ignore=skip)
    (COPY / ".nooa").mkdir()
    shutil.copy2(ROOT / ".nooa" / "llm_config.yaml", COPY / ".nooa" / "llm_config.yaml")


async def main():
    make_copy()
    fake, fserver, ftask = await serve(FAKE_PORT, drive_speed=3.0)
    fake.image_jpeg = PHOTO.read_bytes()                         # 前鏡頭：真車照片
    home = PLACES["home"]
    fake.x, fake.y, fake.yaw = home["x"], home["y"], float(home["yaw"])
    path: list = []
    tracker = asyncio.create_task(track(fake, path))
    env = {**os.environ, "PYTHONPATH": str(COPY), "DEEPSEEK_KEY": os.environ.get("DEEPSEEK_KEY", "not-needed")}
    log = open(LOG, "w")
    real = [p for p in (ROOT / "runs" / "schedules.db", ROOT / "runs" / "memory" / "memory.db") if p.exists()]
    before = {p: p.stat().st_mtime for p in real}
    srv = subprocess.Popen([sys.executable, "-m", "frontend.server", "--port", str(UI_PORT),
                            "--url", f"ws://127.0.0.1:{FAKE_PORT}"], cwd=COPY, env=env, stdout=log, stderr=log)
    ui = UI()
    try:
        for _ in range(60):                                      # 等 server 連上假車
            await asyncio.sleep(1)
            if "agent 就緒" in LOG.read_text():
                break
        else:
            raise RuntimeError(f"UI server did not connect to the fake robot; see {LOG}")
        _reader = asyncio.create_task(ui.run())
        await asyncio.sleep(2)

        # 1. 設排程：兩三分鐘後
        now = datetime.now()
        at = (now + timedelta(minutes=4 if now.second > 30 else 3)).replace(second=0, microsecond=0)
        print(f"\n1. 設排程（{at:%H:%M}）")
        r = await ui.say(f"每天 {at:%H:%M} 執行巡檢 inspection")
        if r and r["status"] == "stopped" and "did not decide" in r["message"]:     # DeepSeek 逾時：像操作員一樣再說一次
            print("  （DeepSeek 逾時，再說一次）")
            r = await ui.say(f"每天 {at:%H:%M} 執行巡檢 inspection")
        db = sqlite3.connect(STATE / "schedules.db")
        db.row_factory = sqlite3.Row
        jobs = [dict(j) for j in db.execute("SELECT * FROM jobs")]
        check(r is not None and r["status"] == "done", "agent 存好排程並回報")
        check((STATE / "schedules.db").exists(), f"排程存在複本的 runs/schedules.db（{STATE}）")
        check(len(jobs) == 1 and jobs[0]["cron"].split()[:2] == [str(at.minute), str(at.hour)]
              and "巡檢" in jobs[0]["prompt"], f"排程內容：{jobs}")

        # 2. 等排程自己觸發
        wait_s = (at - datetime.now()).total_seconds() + 60
        print(f"\n2. 等排程到點（約 {wait_s:.0f} s）")
        t_fire = time.time()
        u = await ui.wait(lambda m: m.get("type") == "user" and m.get("source"), wait_s, after=t_fire)
        check(u is not None, "排程到點，server 自己送出指令（對話裡標成排程）")
        for _ in range(900):                                     # 等排程那次真的結束（包含模型逾時後的重試）
            runs = [dict(x) for x in db.execute("SELECT * FROM job_runs")]
            if runs and all(x["status"] != "running" for x in runs):
                break
            await asyncio.sleep(1)
        await asyncio.sleep(1)
        retried = any("模型沒做出決定" in m.get("text", "") for m in ui.msgs if m.get("type") == "log")
        if retried:
            print("     （這次 DeepSeek 第一次逾時，server 自動重試）")
        r1 = [m for m in ui.msgs if m.get("type") == "result" and m["_rx"] >= t_fire]
        check(bool(r1) and r1[-1]["status"] == "done", "排程觸發的巡檢跑完")
        runs = [dict(x) for x in db.execute("SELECT * FROM job_runs")]
        check(len(runs) == 1 and runs[0]["status"] == "done", f"排程紀錄：{[(x['status'], x['message'][:80]) for x in runs]}")
        check(len(fake.spins) == 9, f"排程那趟原地轉了 9 次（每站 3 次）：{len(fake.spins)}")
        n_path = len(path)

        # 3. 手動再跑一趟（測「跟上一趟比」）
        print("\n3. 再跑一趟巡檢")
        r2 = await ui.say("執行巡檢")
        check(r2 is not None and r2["status"] == "done", "第二趟巡檢跑完")

        # 4. 撈紀錄
        print("\n4. 撈今天的紀錄")
        r3 = await ui.say("給我今天的巡檢紀錄，整理一下")
        check(r3 is not None and r3["status"] == "done" and "204" in r3["message"], "recall 整理出今天的紀錄")
        tools = [m for m in ui.msgs if m.get("type") == "agent" and m.get("kind") == "tool_end" and m["tool"] == "recall"]
        check(bool(tools) and bool(tools[-1].get("images")), "recall 附了照片（UI 顯示縮圖）")

        # ── 檢查資料庫和車子實際走過的路 ──
        print("\n檢查")
        mem = sqlite3.connect(STATE / "memory" / "memory.db")
        mem.row_factory = sqlite3.Row
        pr = [dict(x) for x in mem.execute("SELECT * FROM patrol_runs ORDER BY id")]
        check(len(pr) == 2 and all(x["status"] == "done" for x in pr), f"兩趟巡檢都 done：{[(x['status'], x['note']) for x in pr]}")
        obs = [dict(x) for x in mem.execute("SELECT * FROM observations ORDER BY id")]
        check(len(obs) == 2 * PER_RUN, f"{2 * PER_RUN} 張照片（實際 {len(obs)}）")
        check(all(o["ok"] for o in obs), f"全部有描述（失敗：{[o['error'] for o in obs if not o['ok']]}）")
        check(all((STATE / "memory" / o["photo"]).exists() for o in obs if o["photo"]), "照片檔都在")
        for run in pr:
            mine = [o for o in obs if o["run_id"] == run["id"]]
            for stop in ROUTE["stops"]:
                hs = sorted(round(((o["heading_deg"] - PLACES[stop]["yaw"] + 180) % 360) - 180) for o in mine
                            if o["place"] == stop)
                check(len(hs) == len(EXPECT) and all(min(abs(h - e), 360 - abs(h - e)) <= 5 for h, e in
                                                      zip(hs, EXPECT)),
                      f"第 {run['id']} 趟 {stop}：方向 {hs}（應該 {EXPECT}）")
        second = [o for o in obs if o["run_id"] == pr[-1]["id"]]
        check(all(o["prev_id"] for o in second), "第二趟每張都跟上一趟同方向那張比較")
        prev_ok = all(o["prev_id"] and next((p for p in obs if p["id"] == o["prev_id"]), {}).get("place") == o["place"]
                      for o in second)
        check(prev_ok, "比較的是同一個地點")
        ch = [json.loads(o["changes"]) for o in second]
        print(f"     （同一張照片，第二趟報的變化：{sum(bool(c) for c in ch)}/12 張有，例：{next((c for c in ch if c), [])}）")
        first_path = path[:n_path]
        for stop in ROUTE["stops"]:
            check(reached(first_path, stop), f"排程那趟車子到過 {stop}")
        check(reached(path[-30:], ROUTE["return"]), "最後回到 home")
        check(len(fake.spins) == 18 and all(abs(s - 90) < 1 for s in fake.spins), f"原地左轉 90° 共 18 次：{fake.spins}")
        check(any((STATE / "agent").glob("*.jsonl")), "agent 紀錄也寫在複本的 runs/agent")
        check(all(p.stat().st_mtime == t for p, t in before.items())
              and ((ROOT / "runs" / "schedules.db").exists() == (ROOT / "runs" / "schedules.db" in before))
              and ((ROOT / "runs" / "memory" / "memory.db").exists() == (ROOT / "runs" / "memory" / "memory.db" in before)),
              "沒動到真的 runs/schedules.db、runs/memory")
        ex = json.loads(second[0]["notable"]), second[0]["summary"]
        print(f"     （描述範例：{ex[1][:120]}）")
    finally:
        srv.terminate()
        try:
            srv.wait(10)
        except subprocess.TimeoutExpired:
            srv.kill()
        tracker.cancel()
        ftask.cancel()
        fserver.close()
        log.close()
    print(f"\n{'全部通過' if not failures else f'{len(failures)} 項失敗'}（複本：{COPY}；server log：{LOG}）")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    asyncio.run(main())

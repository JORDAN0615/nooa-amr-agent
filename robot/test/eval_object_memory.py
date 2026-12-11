"""物件記憶的指令測試集：真的 deepseek 在假 Perceptor 上跑，看 agent 有沒有照「先問再開、不信就不開、
到了沒看到就停」做（2026-12-11）。

    uv run python -m robot.test.eval_object_memory          # 全部
    uv run python -m robot.test.eval_object_memory 1 3      # 只跑第 1、3 個情境

每個情境：新的記憶庫（先放好已知物件）、同一個對話依序說幾句話。偵測器是假的：只有車子在 back_corner 附近、
而且情境說東西還在，才看得到滅火器；審核員一律通過（這裡測的是 agent 的決定，不是偵測）。
假車 x > 15 的目標會 ABORTED，所以 back_corner 移到 x = 12。模型每次回答不一定一樣，同一條偶爾失敗不一定是規則錯。
"""
import asyncio
import json
import math
import os
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")

from nooa.unifiedllm import get_llm_client

from robot.agent import LlmPlanner, RobotAgent, RobotSkills
from robot.fake_rosbridge import serve
from robot.memory import MemoryStore
from robot.object_nav import DetectorLocator

PORT, DPORT = 9240, 9241
OUT = Path("runs/eval_object_memory")
BC = (12.0, 0.42)
STATE = {"fake": None, "present": True}


class Detector(BaseHTTPRequestHandler):
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"]))).get("query", "")
        f = STATE["fake"]
        near = math.dist((f.x, f.y), BC) < 2.0
        boxes = [{"box": [300, 150, 340, 260], "score": 0.7, "label": q}] \
            if near and STATE["present"] and "extinguisher" in q.lower() else []
        b = json.dumps({"boxes": boxes, "width": 640, "height": 360, "ms": 1}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


class PassLocator(DetectorLocator):
    """審核員一律通過（固定不動），測 agent 的決定用。"""

    async def review(self, image_path, request, cands, timeout):
        self.last["review"] = {"verified": True, "stays_put": True, "seen_as": request, "reason": "eval"}
        return 0


H = 3600
EXT = dict(name="red fire extinguisher", x=12.9, y=1.67, goal=(12.7, 1.14, 68.6), place="back_corner",
           mobility="fixed", seen=(12.0, 0.42, -73.0), verified=True)
CHAIR = dict(name="red chair", x=4.0, y=-5.5, goal=(4.0, -5.0, -90), place="room_205", mobility="movable",
             verified=True)

# (說明, 已知物件 [(紀錄, 幾小時前看到)], 東西還在不在, [(說的話, 預期)])
# 預期：tools = 這句一定要用到的；never = 這句不能用的；moved = 這句車子有沒有開走；status = done / asked
SCENARIOS = [
    ("帶我去找滅火器 → 先問 → 好 → 開過去確認", [(EXT, 30)], True, [
        ("帶我去找滅火器", {"tools": ["offer_known_object"], "never": ["go_to_known_object", "go_to_place"],
                         "status": "asked", "moved": False}),
        ("好", {"tools": ["go_to_known_object"], "never": ["go_to_place", "go_to_pose"], "status": "done",
               "moved": True}),
    ]),
    ("帶我去找滅火器 → 先問 → 不用了", [(EXT, 2)], True, [
        ("帶我去找滅火器", {"tools": ["offer_known_object"], "status": "asked", "moved": False}),
        ("不用了，謝謝", {"never": ["go_to_known_object", "go_to_place", "go_to_object"], "moved": False}),
    ]),
    ("會搬動的椅子 30 小時前看到：不信、不開", [(CHAIR, 30)], True, [
        ("帶我去找紅色椅子", {"never": ["offer_known_object", "go_to_known_object", "go_to_place", "go_to_pose"],
                          "moved": False}),
    ]),
    ("只問在哪：不動", [(EXT, 5)], True, [
        ("滅火器在哪", {"never": ["go_to_object", "go_to_known_object", "go_to_place", "offer_known_object"],
                    "moved": False, "says": "back_corner"}),
    ]),
    ("東西被拿走：到了沒看到就停", [(EXT, 3)], False, [
        ("帶我去找滅火器", {"tools": ["offer_known_object"], "status": "asked", "moved": False}),
        ("可以，走吧", {"tools": ["go_to_known_object"], "never": ["go_to_place", "go_to_pose", "recall"],
                     "moved": True, "missing": True}),
    ]),
]


def judge(r, exp, start, store) -> list[str]:
    used = [s.skill for s in r.steps if s.ok]
    tried = [s.skill for s in r.steps]
    bad = []
    for t in exp.get("tools", []):
        if t not in used:
            bad.append(f"did not use {t}")
    for t in exp.get("never", []):
        if t in tried:
            bad.append(f"tried {t}")
    if "status" in exp and r.status != exp["status"]:
        bad.append(f"status {r.status} (expected {exp['status']})")
    moved = math.dist((r.final["x"], r.final["y"]), (start["x"], start["y"])) > 0.5
    if "moved" in exp and moved != exp["moved"]:
        bad.append("moved" if moved else "did not move")
    if exp.get("says") and exp["says"] not in r.message and "後面" not in r.message and "角落" not in r.message:
        bad.append(f"answer does not say where ({exp['says']})")
    if exp.get("missing") and store.get_object(1).status != "missing":
        bad.append("record not marked missing")
    return bad


async def run(n, title, known, present, talk, be, fake, llm, log) -> dict:
    STATE["present"] = present
    mem = OUT / f"s{n}"
    shutil.rmtree(mem, ignore_errors=True)
    be.cfg["memory"] = {**be.cfg.get("memory", {}), "dir": str(mem / "memory")}
    be.cfg["object_nav"]["image_dir"] = str(mem / "obj")
    s = MemoryStore(mem / "memory")
    now = time.time()
    for rec, hours in known:
        s.remember_object(**rec, t=now - hours * H)
    s.close()
    fake.x, fake.y, fake.yaw = 0.0, 0.0, 0.0
    fake.set_reported(*fake.true_pose())
    await asyncio.sleep(0.5)
    skills = RobotSkills(be, llm, locator=PassLocator(f"http://127.0.0.1:{DPORT}"), log=lambda *a: None)
    agent = RobotAgent(skills, LlmPlanner(llm), {"log_dir": str(mem / "agent")}, log=lambda *a: None)
    out = {"n": n, "title": title, "turns": []}
    print(f"\n[{n}] {title}")
    for text, exp in talk:
        start = skills.state()
        r = await agent.handle(text)
        bad = judge(r, exp, start, skills.skills["objects"].store)
        steps = " → ".join(f"{st.skill}{'' if st.ok else '✗'}" for st in r.steps)
        print(f"   {'✅' if not bad else '❌'} 「{text}」 {steps}  ({r.seconds:.0f} s)")
        print(f"      {r.status}: {r.message[:160]}")
        for b in bad:
            print(f"      ✗ {b}")
        out["turns"].append({"say": text, "ok": not bad, "problems": bad, "status": r.status, "message": r.message,
                             "steps": [{"skill": st.skill, "args": st.args, "ok": st.ok, "result": st.result[:300]}
                                       for st in r.steps], "seconds": r.seconds})
    skills.close()
    return out


async def main():
    pick = {int(a) for a in sys.argv[1:]}
    OUT.mkdir(parents=True, exist_ok=True)
    srv = HTTPServer(("127.0.0.1", DPORT), Detector)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    fake, server, task = await serve(PORT, drive_speed=4.0)
    STATE["fake"] = fake
    llm = get_llm_client("deepseek")
    from robot.ros2_backend import Ros2Backend
    results = []
    try:
        async with Ros2Backend(url=f"ws://127.0.0.1:{PORT}") as be:
            be.places["back_corner"] = {**be.places["back_corner"], "x": BC[0], "y": BC[1]}
            be.cfg["places"] = be.places
            be.cfg["schedule"] = {**be.cfg.get("schedule", {}), "db": str(OUT / "schedules.db")}
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(1.5)
            fake.image_jpeg = Path("robot/test/data/front_view.jpg").read_bytes()
            for n, (title, known, present, talk) in enumerate(SCENARIOS, 1):
                if pick and n not in pick:
                    continue
                results.append(await run(n, title, known, present, talk, be, fake, llm, print))
    finally:
        await llm.aclose()
        task.cancel()
        server.close()
        srv.shutdown()
    turns = [t for r in results for t in r["turns"]]
    ok = sum(t["ok"] for t in turns)
    path = OUT / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print(f"\n{ok}/{len(turns)} 句符合預期；結果：{path}")


if __name__ == "__main__":
    asyncio.run(main())

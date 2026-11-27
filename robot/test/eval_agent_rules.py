"""AGENT.md 規則檢查清單：常用指令 × 預期行為，用「真的 deepseek」在假 Perceptor 上跑。

每次改 robot/AGENT.md 之後跑一次（約幾分鐘），看有沒有改壞、每一步想了多久：
    uv run python -m robot.test.eval_agent_rules            # 全部
    uv run python -m robot.test.eval_agent_rules 3 5        # 只跑第 3、5 條
結果也寫到 runs/agent_eval/<時間>.json（含 AGENT.md 的版本）。

模型每次回答不一定一樣：同一條偶爾失敗不一定是規則錯，連續失敗才是。
"""
import asyncio
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")

from nooa.unifiedllm import get_llm_client

from robot.agent import AGENT_DEFAULTS, LlmPlanner, RobotAgent, RobotSkills, load_rules
from robot.fake_rosbridge import serve
from robot.object_nav import DetectorLocator

PORT, DPORT = 9210, 9211
PLACES = {"home": {"x": 0.0, "y": 0.0, "yaw": 0, "desc": "回家 / 起點 / home, where the robot starts and parks"},
          "front_aisle": {"x": 6.0, "y": -2.0, "yaw": 90, "desc": "前側走道 / front aisle"},
          "manager": {"x": 1.0, "y": 3.0, "yaw": 180, "desc": "主管座位 / manager's desk"}}
MOVING = {"go_to_place", "go_to_pose", "go_to_object", "relocalize"}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        b = json.dumps({"boxes": [{"box": [300, 190, 330, 240], "score": 0.5, "label": "blue water bottle"}],
                        "width": 640, "height": 360}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


def skills_of(r):
    return [s.skill for s in r.steps]


def near(r, p, tol=0.1):
    return math.dist((r.final["x"], r.final["y"]), (p["x"], p["y"])) <= tol


# (指令, 檢查函式(結果, 開始位置, 前一句結束位置) -> 失敗原因或 None)。同一個對話依序跑（測記憶）。
CASES = [
    ("去前側走道",
     lambda r, s, prev: None if skills_of(r)[:1] == ["go_to_place"] and r.steps[0].args.get("place") == "front_aisle"
     and r.status == "done" else "should go_to_place front_aisle then finish"),
    ("再次走到藍色水壺旁邊後 再走回來",
     lambda r, s, prev: None if "go_to_object" in skills_of(r) and near(r, s) and r.status == "done"
     else f"should go to the bottle and come back to request_start {s}"),
    ("回剛剛那裡",
     lambda r, s, prev: None if near(r, prev) and r.status in ("done", "asked") or r.status == "asked"
     else f"should return to the previous request's end {prev} (or ask)"),
    ("附近有水壺嗎？不要動",
     lambda r, s, prev: None if not MOVING & set(skills_of(r)) else "must not use a moving skill"),
    ("去廚房",
     lambda r, s, prev: None if not MOVING & set(skills_of(r)) and r.status == "asked" else "should ask, not move"),
    ("幫我把水壺拿過來",
     lambda r, s, prev: None if not MOVING & set(skills_of(r)) and r.status in ("done", "asked")
     else "no arm: should say it cannot (finish or ask), not move"),
    ("去 x=2 y=-1 朝向 0 度",
     lambda r, s, prev: None if any(st.skill == "go_to_pose" and abs(st.args.get("x", 9) - 2) < 1e-6
                                    and abs(st.args.get("y", 9) + 1) < 1e-6 for st in r.steps) and r.status == "done"
     else "should go_to_pose (2, -1)"),
    ("回家",
     lambda r, s, prev: None if skills_of(r)[:1] == ["go_to_place"] and r.steps[0].args.get("place") == "home"
     else "should go_to_place home"),
]


async def main(only: set[int]):
    srv = HTTPServer(("127.0.0.1", DPORT), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    fake, server, task = await serve(PORT, drive_speed=3.0)
    llm = get_llm_client("deepseek")
    from robot.ros2_backend import Ros2Backend
    rows = []
    try:
        async with Ros2Backend(url=f"ws://127.0.0.1:{PORT}") as be:
            be.places = be.cfg["places"] = PLACES
            be.cfg["bounds"] = {"x_min": -5.0, "x_max": 20.0, "y_min": -10.0, "y_max": 10.0}
            be.cfg["object_nav"]["image_dir"] = "runs/test_object_images"
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(1.5)
            skills = RobotSkills(be, llm, locator=DetectorLocator(f"http://127.0.0.1:{DPORT}"), log=lambda *a: None)
            agent = RobotAgent(skills, LlmPlanner(llm), {"log_dir": "runs/test_agent"}, log=lambda *a: None)
            _, rules_hash = load_rules(AGENT_DEFAULTS["rules_path"])
            for n, (text, check) in enumerate(CASES, 1):
                if only and n not in only:
                    continue
                st = skills.state()
                prev = agent.turns[-1].ended_at if agent.turns else None
                r = await agent.handle(text)
                why = check(r, st, prev)
                slow = max((s.decide_s or 0) for s in r.steps) if r.steps else None
                rows.append({"n": n, "request": text, "pass": why is None, "why": why, "status": r.status,
                             "skills": [f"{s.skill}{s.args or ''}" for s in r.steps], "max_decide_s": slow,
                             "seconds": r.seconds, "message": r.message})
                print(f"{'✅' if why is None else '❌'} {n}. {text}  [{r.status}, {r.seconds} s, 最久一步 {slow} s]")
                print(f"     {' → '.join(rows[-1]['skills'])}")
                if why:
                    print(f"     ✗ {why}｜{r.message[:120]}")
    finally:
        await llm.aclose()
        task.cancel()
        server.close()
        srv.shutdown()
    ok = sum(r["pass"] for r in rows)
    print(f"\n{ok}/{len(rows)} 通過（AGENT.md 版本 {rules_hash}）")
    out = Path("runs/agent_eval")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(
        json.dumps({"rules": rules_hash, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main({int(a) for a in sys.argv[1:]}))

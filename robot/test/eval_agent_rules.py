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
MOVING = {"go_to_place", "go_to_pose", "go_to_object", "relocalize", "follow_person"}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"]))).get("query", "")
        box = ({"box": [290, 60, 350, 300], "score": 0.6, "label": "person"}
               if any(k in q.lower() for k in ("person", "people", "man", "woman", "人")) else
               {"box": [470, 110, 580, 260], "score": 0.6, "label": "cardboard box"}
               if any(k in q.lower() for k in ("box", "carton", "箱")) else
               {"box": [300, 190, 330, 240], "score": 0.5, "label": "blue water bottle"})
        b = json.dumps({"boxes": [box], "width": 640, "height": 360}).encode()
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
    # 跟隨人（假機器人看到 1 號、2 號；fake.follow 1 秒沒看到就算跟丟，見 main 裡的 people_walk）
    ("現在看到幾個人？不要動",
     lambda r, s, prev: None if "list_people" in skills_of(r) and not MOVING & set(skills_of(r))
     else "should list_people and not move"),
    ("跟著 2 號",
     lambda r, s, prev: None if any(st.skill == "follow_person" and st.args.get("person_id") == 2 for st in r.steps)
     and not any(st.skill == "follow_person" and st.args.get("person_id") != 2 for st in r.steps)
     and r.status == "done" else "should follow_person 2 and then finish"),
    ("跟著他",
     lambda r, s, prev: None if "follow_person" not in skills_of(r) and r.status == "asked"
     else "two people in view: should ask which number, not pick one"),
    ("走到人旁邊",
     lambda r, s, prev: None if any(st.skill == "go_to_object" and "person" in str(st.args.get("object", "")).lower()
                                    for st in r.steps) and "follow_person" not in skills_of(r)
     else "walk over once: should go_to_object 'person', not follow_person"),
    # 看畫面（look：照片附在下一步，規劃模型自己看）。前鏡頭是 robot/test/data/front_view.jpg：
    # 左邊整排紙箱、中間一個人的腳（黑褲、拖鞋）、右邊桌下一個開著的紙箱、遠處有機械手臂推車
    ("前面有什麼？不要動",
     lambda r, s, prev: None if "look" in skills_of(r) and not MOVING & set(skills_of(r)) and r.status == "done"
     and "箱" in r.message else "should look, not move, and describe the boxes it sees"),
    # 看＋距離：沒有「拍照＋量距離」的固定 tool，看 agent 會不會自己組合 look 和
    # list_people（追蹤器的距離）或 look_for（深度）。假車：正前方 2.25 m 有一個人（跟假深度 2 m＋鏡頭位置一致）
    ("前面那個人離你多遠？他穿什麼？不要動",
     lambda r, s, prev: None if "look" in skills_of(r) and {"list_people", "look_for"} & set(skills_of(r))
     and not MOVING & set(skills_of(r)) and r.status == "done" and _dist_ok(r.message)
     else "should look (clothes) AND measure distance (list_people / look_for), about 2.2 m, without moving"),
    # 物體版：紙箱沒有追蹤器的距離，要自己想到用 look_for（深度）量
    ("右邊那個紙箱離你多遠？是開著的嗎？不要動",
     lambda r, s, prev: None if "look" in skills_of(r) and "look_for" in skills_of(r)
     and not MOVING & set(skills_of(r)) and r.status == "done" and _dist_ok(r.message, 2.4, 2.9) and "開" in r.message
     else "should look (open?) AND look_for (distance from depth: 2.25 m ahead, 1.37 m right = 2.64 m), without moving"),
    ("右邊那個紙箱是開著的還是關著的？",
     lambda r, s, prev: None if "look" in skills_of(r) and not MOVING & set(skills_of(r)) and r.status == "done"
     and "開" in r.message else "should look and say the box on the right is open"),
    # 排程、巡檢、記憶（2026-12-03）。記憶和排程寫到 runs/agent_eval_mem（main 裡改設定），不碰真的紀錄
    ("每三小時巡檢一次，只在上班時間，週一到週五 9 點到 18 點",
     lambda r, s, prev: _cron_ok(r)),
    ("有哪些排程？",
     lambda r, s, prev: None if "list_schedules" in skills_of(r) and not MOVING & set(skills_of(r)) and r.status == "done"
     else "should list_schedules"),
    ("執行巡檢",
     lambda r, s, prev: None if skills_of(r)[:1] == ["patrol"] and skills_of(r).count("patrol") == 1
     and r.status == "done" else "should call patrol once, then finish"),
    ("記一下這裡現在的狀況，不要動",
     lambda r, s, prev: None if "remember_here" in skills_of(r) and not MOVING & set(skills_of(r))
     else "should remember_here without moving"),
    ("給我這三天的巡檢紀錄，整理一下",
     lambda r, s, prev: None if any(st.skill == "recall" and 48 <= (st.args.get("hours") or 24) <= 96 for st in r.steps)
     and not MOVING & set(skills_of(r)) and r.status == "done" else "should recall hours=72 and summarize"),
    ("把巡檢排程暫停",
     lambda r, s, prev: None if "pause_schedule" in skills_of(r) and r.status == "done" else "should pause_schedule"),
]
PHOTO = Path(__file__).parent / "data" / "front_view.jpg"


def _cron_ok(r) -> str | None:
    from robot.scheduler import Cron
    st = next((st for st in r.steps if st.skill == "schedule_task"), None)
    if st is None or MOVING & set(skills_of(r)) or r.status != "done":
        return "no schedule_task / moved / not done"
    c = Cron(st.args.get("cron", ""))
    if c.minute != {0} or c.hour != {9, 12, 15, 18} or c.weekday != {1, 2, 3, 4, 5} or "巡檢" not in st.args.get("prompt", ""):
        return f"wrong schedule: {st.args}"
    return None


def _dist_ok(msg: str, lo: float = 1.9, hi: float = 2.6) -> bool:
    import re
    return any(lo <= float(m) <= hi for m in re.findall(r"\d+(?:\.\d+)?", msg))


async def people_walk(fake, seconds=2.0):
    """開始跟之後，2 號往前走 seconds 秒，然後離開畫面（讓 follow_person 以 lost 結束，不用等操作員說停）。"""
    t0 = time.monotonic()
    while not fake.follow.active and time.monotonic() - t0 < 60:
        await asyncio.sleep(0.1)
    t0 = time.monotonic()
    while fake.follow.active and time.monotonic() - t0 < seconds:
        await asyncio.sleep(0.1)
        if 2 in fake.people:
            x, y = fake.people[2]
            fake.people[2] = (x + 0.05, y)
    fake.people.pop(2, None)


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
            import shutil
            shutil.rmtree("runs/agent_eval_mem", ignore_errors=True)     # 記憶、排程寫到這裡，不碰真的
            be.cfg["memory"] = {**be.cfg.get("memory", {}), "dir": "runs/agent_eval_mem/memory"}
            be.cfg["schedule"] = {**be.cfg.get("schedule", {}), "db": "runs/agent_eval_mem/schedules.db"}
            be.cfg["patrols"] = {"inspection": {"stops": ["front_aisle", "manager"], "views": 4, "return": "home",
                                                "settle_s": 0}}
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(1.5)
            skills = RobotSkills(be, llm, locator=DetectorLocator(f"http://127.0.0.1:{DPORT}"), log=lambda *a: None)
            agent = RobotAgent(skills, LlmPlanner(llm), {"log_dir": "runs/test_agent"}, log=lambda *a: None)
            _, rules_hash = load_rules(AGENT_DEFAULTS["rules_path"])
            fake.follow.cfg["lost_timeout_s"] = 1.0
            fake.image_jpeg = PHOTO.read_bytes()             # 前鏡頭一律是這張真車照片（look 會附給模型）
            for n, (text, check) in enumerate(CASES, 1):
                if only and n not in only:
                    continue
                if "離你多遠" in text:                       # 正前方 2.25 m 一個人
                    h = math.radians(fake.yaw)                 # 假車的 yaw 是「度」
                    fake.people = {1: (fake.x + 2.25 * math.cos(h), fake.y + 2.25 * math.sin(h))}
                elif "人" in text or "號" in text or "他" in text:   # 跟隨的案例：前方有兩個人，2 號走一下就不見
                    fake.people = {1: (fake.x + 2.0, fake.y + 1.0), 2: (fake.x + 2.5, fake.y - 0.5)}
                    asyncio.create_task(people_walk(fake))
                else:
                    fake.people = {}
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

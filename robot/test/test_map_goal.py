"""網頁展開的地圖上點一個點送導航目標（2026-12-15 Jordan：點小地圖展開整張地圖，點地圖送 goal，車頭朝行進方向）。

1. map_goal：車頭朝「車子 → 目標」的方向；太近、不知道車子位置、座標不是數字 → 不送，原因給操作員看。
2. RobotAgent.run_tool：不問規劃模型，直接跑 go_to_pose（假車真的收到那個目標和朝向）；
   超出範圍在送出前就擋下（車子沒收到目標）；開到一半按停會中斷；每一步照樣有 tool_start／tool_end，
   記進 earlier_turns（下一句話「回剛剛那裡」用得到）。
3. UI server 的 /ws map_goal：車子閒著才開始（用 run_tool、不經模型），
   忙著、急停、沒連上、目標太近都回 busy 訊息、不開始；點的目標不排隊。

只連假車（robot/fake_rosbridge.py），不連模型。執行：uv run python -m robot.test.test_map_goal
"""
import asyncio
import math
from types import SimpleNamespace

import aiohttp
from aiohttp import web

from robot.agent import OperatorAction, RobotAgent, RobotSkills
from robot.fake_rosbridge import serve
from robot.minimap import map_goal
from robot.ros2_backend import Ros2Backend

FAKE_PORT, UI_PORT = 9262, 9263
URL = f"ws://127.0.0.1:{FAKE_PORT}"


class NoPlanner:
    """run_tool 不能問模型。"""

    async def next_action(self, *a, **k):
        raise AssertionError("run_tool must not ask the planner model")


def expect_value_error(contains, *args, **kw):
    try:
        map_goal(*args, **kw)
    except ValueError as e:
        assert contains in str(e), e
        return
    raise AssertionError(f"expected ValueError containing {contains!r}")


def goal_msgs(fake):
    return [m for t, m in fake.received if t == "/goal_pose"]


def yaw_of(q):
    return math.degrees(2 * math.atan2(q["z"], q["w"]))


def part1():
    here = {"x": 1.0, "y": 2.0, "yaw": 135.0}            # 車子現在朝哪不影響：只看車子 → 目標
    assert map_goal(here, 4.0, 2.0) == (4.0, 2.0, 0.0)
    assert map_goal(here, 1.0, 5.0) == (1.0, 5.0, 90.0)
    assert map_goal(here, -2.0, 2.0) == (-2.0, 2.0, 180.0)
    assert map_goal(here, 0.0, 1.0) == (0.0, 1.0, -135.0)
    assert map_goal(here, "3.456", 2.0004) == (3.46, 2.0, 0.0), "網頁送來的字串也行，座標留到公分"
    expect_value_error("太近", here, 1.2, 2.1)
    expect_value_error("太近", here, 1.5, 2.0, min_dist_m=0.6)
    expect_value_error("不知道車子在地圖上的位置", None, 4.0, 2.0)
    for bad in (None, "abc", float("nan"), float("inf")):
        expect_value_error("不是數字", here, bad, 2.0)
    print("  ✅ map_goal：車頭朝行進方向（車子 → 目標）；太近、沒有位置、座標壞掉都不送")


async def part2(be, fake):
    skills = RobotSkills(be, llm=None, log=lambda *a: None)
    evs = []
    ag = RobotAgent(skills, NoPlanner(), {"log_dir": "runs/test_map_goal"}, lambda *a: None)
    ag.on_event = evs.append

    fake.x, fake.y, fake.yaw = 0.0, 0.0, 0.0
    fake.set_reported(*fake.true_pose())
    x, y, yaw = map_goal(be._pose(), 2.0, 1.5)
    r = await ag.run_tool("地圖點選目標", OperatorAction(skill="go_to_pose", reason="map", x=x, y=y, yaw_deg=yaw))
    assert r.status == "done" and [s.skill for s in r.steps] == ["go_to_pose"] and r.steps[0].ok, r
    g = goal_msgs(fake)[-1]["pose"]
    assert (g["position"]["x"], g["position"]["y"]) == (2.0, 1.5), g
    assert abs(yaw_of(g["orientation"]) - math.degrees(math.atan2(1.5, 2.0))) < 0.2, g["orientation"]
    assert math.dist((r.final["x"], r.final["y"]), (2.0, 1.5)) < 0.06, r.final
    kinds = [e["type"] for e in evs]
    assert kinds == ["turn_start", "tool_start", "tool_end", "turn_end"], kinds
    assert ag.turns[-1].request == "地圖點選目標" and ag.turns[-1].outcome.startswith("done"), ag.turns
    print("  ✅ run_tool：不問模型直接 go_to_pose，假車收到目標和朝向、開到了；事件和 earlier_turns 照常")

    n = len(goal_msgs(fake))
    evs.clear()
    r = await ag.run_tool("地圖點選目標", OperatorAction(skill="go_to_pose", reason="map", x=99.0, y=0.0, yaw_deg=0.0))
    assert r.status == "stopped" and "沒有執行" in r.message and "outside the allowed area" in r.message, r.message
    assert len(goal_msgs(fake)) == n, "超出範圍：車子不能收到目標"
    assert [e["type"] for e in evs] == ["turn_start", "rejected", "turn_end"], evs
    print("  ✅ 超出允許範圍：送出前就擋下，車子沒收到目標")

    evs.clear()
    t = asyncio.ensure_future(ag.run_tool("地圖點選目標",
                                          OperatorAction(skill="go_to_pose", reason="map", x=12.0, y=0.0, yaw_deg=-170.0)))
    while not any(e["type"] == "tool_start" for e in evs):
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.4)
    ag.request_stop()
    r = await asyncio.wait_for(t, 5)
    assert r.status == "stopped" and "已中斷" in r.message, r
    assert [e["type"] for e in evs] == ["turn_start", "tool_start", "tool_end", "turn_end"], evs
    assert math.dist((fake.x, fake.y), (12.0, 0.0)) > 3, "按停之後車子不能自己開到目的地"
    print("  ✅ 開到一半按停：go_to_pose 中斷、Nav2 目標取消")


class FakeAgent:
    def __init__(self):
        self.ran: list = []
        self.gate = asyncio.Event()
        self._stop = asyncio.Event()
        self.s = SimpleNamespace(state=lambda: {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "localization_ok": True},
                                 close=lambda: None)

    def request_stop(self):
        self._stop.set()

    async def handle(self, text):
        raise AssertionError("map goal must not go through the planner")

    async def run_tool(self, text, a):
        self.ran.append((text, a))
        await self.gate.wait()
        return SimpleNamespace(status="done", message="arrived", final={"localization_ok": True}, seconds=0.1,
                               steps=[])


async def drain_until(ws, pred, timeout=4.0):
    end = asyncio.get_event_loop().time() + timeout
    while True:
        m = await ws.receive_json(timeout=max(0.05, end - asyncio.get_event_loop().time()))
        if pred(m):
            return m


async def part3():
    from frontend.server import App, build_app
    a = App(SimpleNamespace(dry_run=True, url="ws://127.0.0.1:1"))
    a.on_log = lambda *parts: None
    fake = FakeAgent()
    a.agent, a.online = fake, True
    a.be = SimpleNamespace(_pose=lambda: {"x": 1.0, "y": 1.0, "yaw": 0.0}, ros=SimpleNamespace(alive=True))
    runner = web.AppRunner(build_app(a))
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", UI_PORT).start()
    try:
        async with aiohttp.ClientSession() as http, http.ws_connect(f"http://127.0.0.1:{UI_PORT}/ws") as ws:
            await drain_until(ws, lambda m: m["type"] == "hello")
            busy = lambda m: m["type"] == "busy"                       # noqa: E731

            await ws.send_json({"type": "map_goal", "x": 1.1, "y": 1.0})
            m = await drain_until(ws, busy)
            assert "太近" in m["text"] and not a.busy() and not fake.ran, m

            a.estopped = True
            await ws.send_json({"type": "map_goal", "x": 1.0, "y": 4.0})
            m = await drain_until(ws, busy)
            assert "緊急停止" in m["text"] and not fake.ran, m
            a.estopped = False

            a.online = False
            await ws.send_json({"type": "map_goal", "x": 1.0, "y": 4.0})
            m = await drain_until(ws, busy)
            assert "沒連上" in m["text"] and not fake.ran, m
            a.online = True

            await ws.send_json({"type": "map_goal", "x": 1.0, "y": 4.0})
            u = await drain_until(ws, lambda m: m["type"] == "user")
            assert u["text"] == "地圖點選目標 (1.00, 4.00)，車頭朝 90°", u
            assert len(fake.ran) == 1 and a.busy()
            act = fake.ran[0][1]
            assert (act.skill, act.x, act.y, act.yaw_deg) == ("go_to_pose", 1.0, 4.0, 90.0), act

            await ws.send_json({"type": "map_goal", "x": 5.0, "y": 1.0})       # 第一個還在跑
            m = await drain_until(ws, busy)
            assert "正在執行任務" in m["text"] and len(fake.ran) == 1 and not a.queue, (m, a.queue)

            fake.gate.set()
            r = await drain_until(ws, lambda m: m["type"] == "result")
            assert r["status"] == "done" and not a.busy(), r
    finally:
        await runner.cleanup()
    print("  ✅ UI server：閒著才送（不經模型）；太近、急停、沒連上、忙著都回訊息不送，點的目標不排隊")


async def main():
    part1()
    fake, server, task = await serve(FAKE_PORT, drive_speed=3.0)
    try:
        async with Ros2Backend(url=URL) as be:
            be.cfg["bounds"] = {"x_min": -5.0, "x_max": 20.0, "y_min": -10.0, "y_max": 10.0}
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(1.5)
            await part2(be, fake)
    finally:
        server.close()
        task.cancel()
    await part3()
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

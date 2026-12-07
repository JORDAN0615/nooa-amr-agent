"""車子沒連上時 agent 的離線模式（2026-12-04）。

1. 工具清單：離線時給模型的 # Skills 只列不用車的 tools；連上時的清單不變。
2. 離線的 RobotSkills：要車的 tool 每一個都在執行前被拒絕（什麼都不送）；查記憶、排程照常；沒有位置可報。
3. 離線的 RobotAgent：叫「去 home」被擋下、模型改用 finish 回報；規則和狀態都說車子沒連上。
4. UI server（App）：連不上就用離線模式、可以問問題、排程照樣跳過；假車開起來後等正在跑的那句話做完才換上、
   對話保留、E-STOP 狀態帶過去；假車關掉就換回離線模式。網頁 /ws 收到問題會交給 agent，不再回「還沒連上車子」。

不連真車、不連 DeepSeek（規劃模型換成照劇本的）。記憶庫、排程庫用 runs/test_offline_agent/。
執行：uv run python -m robot.test.test_offline_agent
"""
import asyncio
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import aiohttp
from aiohttp import web

from robot.agent import OperatorAction, RobotAgent
from robot.backend import RobotError
from robot.fake_rosbridge import serve
from robot.offline_backend import OfflineBackend
from robot.paths import ROOT
from robot.skills import CATALOG, OFFLINE_TOOLS, RobotSkills, skills_guide

OUT = ROOT / "runs" / "test_offline_agent"
FAKE_PORT = 9243            # 假車（rosbridge）
UI_PORT = 9244              # 這個測試開的網頁 /ws
CFG = {"log_dir": str(OUT / "agent")}


class Script:
    """照劇本回答；記下每一輪看到的規則和狀況。delay_s：每一步想多久（模擬模型在想）。"""

    def __init__(self, *actions, delay_s: float = 0.0):
        self.actions, self.seen, self.rules, self.delay_s = list(actions), [], [], delay_s

    async def next_action(self, obs, rules="", images=None):
        self.seen.append(obs)
        self.rules.append(rules)
        await asyncio.sleep(self.delay_s)
        return self.actions.pop(0) if self.actions else A("finish", message="script ended")


def A(skill, **kw):
    return OperatorAction(skill=skill, reason=kw.pop("reason", "test"), **kw)


def offline_be() -> OfflineBackend:
    be = OfflineBackend()
    be.cfg["memory"] = {**be.cfg["memory"], "dir": str(OUT / "memory")}
    be.cfg["schedule"] = {**be.cfg["schedule"], "db": str(OUT / "schedules.db")}
    return be


class ConnectedBe:
    """有連上的假後端（沒有 connected 欄位＝有連上，跟 Ros2Backend 一樣）。"""

    def __init__(self):
        self.cfg = offline_be().cfg


async def main():
    shutil.rmtree(OUT, ignore_errors=True)

    # 1. 工具清單
    assert set(OFFLINE_TOOLS) == {"recall", "list_patrol_runs", "recall_patrol", "schedule_task", "list_schedules",
                                  "pause_schedule", "resume_schedule", "delete_schedule"}, OFFLINE_TOOLS
    off, on = skills_guide(offline=True), skills_guide()
    assert "The robot is NOT connected" in off and "NOT connected" not in on
    for name, spec in CATALOG.items():
        sig = f"`{spec.signature()}`"
        assert sig in on, name
        assert (sig in off) == spec.offline, (name, spec.offline)
    print(f"  ✅ 工具清單：離線只列 {len(OFFLINE_TOOLS)} 個不用車的 tools，連上時 {len(CATALOG)} 個照舊")

    # 2. 離線的 RobotSkills
    sk = RobotSkills(offline_be(), llm=None, log=lambda *a: None)
    assert sk.connected is False
    st = sk.state()
    assert st["connected"] is False and st["x"] is None and st["place"] is None and st["localization_ok"] is False
    assert "NOT connected" in st["localization"], st
    refused = 0
    for name, spec in CATALOG.items():
        if spec.offline:
            continue
        why = sk.check(name, {}, None)
        assert why and why.startswith(f"{name} needs the robot") and "recall" in why, (name, why)
        try:
            await sk.call(name, {})
            raise AssertionError(f"{name} should be refused")
        except RobotError as e:
            assert "needs the robot" in str(e), (name, e)
        refused += 1
    assert sk.check("list_schedules", {}, None) is None
    assert sk.check("recall", {}, None) is None
    assert (await sk.call("list_schedules", {})) == "no schedules"
    out = await sk.call("schedule_task", {"job": "inspection", "cron": "0 9 * * 1-5", "prompt": "執行巡檢 inspection"})
    assert out.startswith("saved new schedule 'inspection'") and "robot is not connected right now" in out, out
    assert "resumed" in (await sk.call("resume_schedule", {"job": "inspection"})) and \
        "not connected" in (await sk.call("resume_schedule", {"job": "inspection"}))
    assert "'inspection'" in await sk.call("list_schedules", {})
    assert (await sk.call("delete_schedule", {"job": "inspection"})) == "schedule 'inspection' deleted"
    assert (await sk.call("recall", {"hours": 24})).endswith("no records."), "記憶庫是空的"
    on_sk = RobotSkills(ConnectedBe(), llm=None, log=lambda *a: None)
    out = await on_sk.call("schedule_task", {"job": "x", "cron": "0 9 * * 1-5", "prompt": "look"})
    assert on_sk.connected and "not connected" not in out, out
    await on_sk.call("delete_schedule", {"job": "x"})
    print(f"  ✅ 離線的 skills：{refused} 個要車的 tool 全部在執行前拒絕；排程、查記憶照常；沒有位置可報；"
          "離線建排程會提醒到點沒連上會跳過")

    # 3. 離線的 RobotAgent：叫它去 home → 擋下 → 模型 finish 告訴操作員
    p = Script(A("go_to_place", place="home"), A("finish", message="車子沒連上，沒辦法去 home"))
    ag = RobotAgent(sk, p, CFG, log=lambda *a: None)
    r = await ag.handle("回 home")
    assert r.status == "done" and r.message == "車子沒連上，沒辦法去 home", r
    assert not r.steps[0].ok and "needs the robot" in r.steps[0].result, r.steps[0]
    assert "The robot is NOT connected" in p.rules[0] and "`go_to_place(" not in p.rules[0]
    assert p.seen[0].robot["connected"] is False and r.final["connected"] is False
    assert ag.turns[-1].ended_at == {"x": None, "y": None, "yaw_deg": None, "place": None}
    rec = json.loads(sorted((OUT / "agent").glob("*.jsonl"))[0].read_text().splitlines()[-1])
    assert rec["connected"] is False
    print("  ✅ 離線的 agent：「回 home」在執行前被擋、模型回報沒連上；規則和狀態都說沒連上；紀錄寫 connected=false")

    # 4. UI server
    from frontend.server import App
    logs: list[str] = []
    a = App(SimpleNamespace(dry_run=False, url=f"ws://127.0.0.1:{FAKE_PORT}"))
    a.on_log = lambda *parts: logs.append(" ".join(str(x) for x in parts))
    make = a._make_agent

    def make_test_agent(*args, **kw):                          # agent 紀錄寫到測試資料夾，不寫進真的 runs/agent
        ag = make(*args, **kw)
        ag.cfg["log_dir"] = str(OUT / "agent")
        return ag
    a._make_agent = make_test_agent
    assert not await a.try_connect(), "假車還沒開"
    assert a.agent is not None and not a.online and not a.agent.s.connected
    assert sum("離線模式" in x for x in logs) == 1, logs
    assert not await a.try_connect() and sum("離線模式" in x for x in logs) == 1, "之後連不上不再印（免得洗版）"
    assert a._schedule_blocked() == "not connected to the robot", "離線時排程照樣跳過"

    # 網頁 /ws：問問題會交給 agent（不再回「還沒連上車子」）
    a.agent.planner = Script(A("finish", message="目前沒有排程"))
    app = web.Application()
    app.router.add_get("/ws", a.handle_ws)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", UI_PORT).start()
    try:
        async with aiohttp.ClientSession() as http, http.ws_connect(f"http://127.0.0.1:{UI_PORT}/ws") as ws:
            hello = await ws.receive_json(timeout=5)
            assert hello["type"] == "hello" and hello["config"]["online"] is False, hello["config"]
            await ws.send_json({"type": "prompt", "text": "現在有哪些排程？"})
            got = []
            while not got or got[-1]["type"] != "result":
                m = await ws.receive_json(timeout=10)
                if m["type"] in ("user", "result", "busy"):
                    got.append(m)
            assert [m["type"] for m in got] == ["user", "result"], got
            assert got[-1]["status"] == "done" and got[-1]["message"] == "目前沒有排程", got[-1]
    finally:
        await runner.cleanup()
    print("  ✅ UI server 連不上車：用離線模式（只印一次）、排程跳過；網頁問問題照樣回答")

    # 假車開起來時正在跑一句話：連上後先等，這句話做完才換上；對話保留、E-STOP 帶過去
    fake, server, ftask = await serve(FAKE_PORT)
    try:
        offline_agent = a.agent
        offline_agent.s.skills["memory"].store, offline_agent.s.skills["schedule"].store   # 開著資料庫
        offline_agent.planner = Script(A("finish", message="想很久"), delay_s=1.5)
        a.turn = asyncio.ensure_future(a.run_turn("你好"))
        await asyncio.sleep(0.2)
        assert await a.try_connect()
        assert a._ready is not None and not a.online and a.agent is offline_agent, "一句話跑到一半不換 agent"
        assert any("等這句話做完再換上" in x for x in logs), logs[-3:]
        a.estopped = True                                       # 等的時候按了 E-STOP
        a.robot_tick()
        assert a.agent is offline_agent, "還在跑"
        status, message, _ = await a.turn
        assert status == "done" and message == "想很久"
        a.robot_tick()
        assert a.online and a._ready is None and a.agent is not offline_agent and a.agent.s.connected
        await asyncio.sleep(0.05)
        assert offline_agent.s.skills["memory"]._store is None and offline_agent.s.skills["schedule"]._store is None, \
            "換下來的 agent 的資料庫連線關掉了"
        assert a.be.estopped is True, "E-STOP 帶到新連線"
        assert [t.request for t in a.agent.turns] == ["現在有哪些排程？", "你好"], a.agent.turns
        reqs = [json.loads(x)["request"] for f in (OUT / "agent").glob("*.jsonl") for x in f.read_text().splitlines()]
        assert reqs[-2:] == ["現在有哪些排程？", "你好"], reqs
        assert a._schedule_blocked() == "E-STOP is on"
        a.estopped = False
        a.be.estop_release()
        assert a._schedule_blocked() is None
        st = a.agent.s.state()
        assert "connected" not in st and st["x"] is not None, st
        print("  ✅ 假車開了：連上後等那句話做完才換上，對話保留，E-STOP 帶過去；換上後排程可以跑")

        # 假車關掉：沒在跑指令就換回離線模式
        server.close()
        await server.wait_closed()
        t0 = time.monotonic()
        while a.be.ros.alive and time.monotonic() - t0 < 5:
            await asyncio.sleep(0.1)
        assert not a.be.ros.alive
        a.robot_tick()
        assert not a.online and not a.agent.s.connected
        assert a.be is None, "斷掉的連線關掉了"
        assert any("連線斷了" in x and "離線模式" in x for x in logs), logs[-3:]
        assert [t.request for t in a.agent.turns] == ["現在有哪些排程？", "你好"]
        assert not await a.try_connect() and a._schedule_blocked() == "not connected to the robot"
        print("  ✅ 假車關掉：換回離線模式，對話保留")
    finally:
        server.close()
        ftask.cancel()
        await a.stop()
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

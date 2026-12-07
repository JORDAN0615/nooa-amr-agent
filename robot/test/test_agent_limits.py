"""agent 的保險（2026-12-07）。

1. tool 裡的程式錯誤（不是 RobotError，例如 KeyError）：以前 handle() 直接中斷，這句話不寫 runs/agent、不進對話記憶、
   網頁時間軸收不了尾。現在記成失敗的一步、這句話停下來、照樣寫紀錄。
2. 對話記憶 earlier_turns 有上限（max_earlier_turns）：每一步都會整份送給模型，以前 UI server 開越久 prompt 越長。
   給模型看的編號（earlier_turns[i].ended_at）跟留下來的對得上。

不連車（用離線的 backend）、不連模型（照劇本回答）。執行：uv run python -m robot.test.test_agent_limits
"""
import asyncio
import json
import shutil

from robot.agent import OperatorAction, RobotAgent
from robot.offline_backend import OfflineBackend
from robot.paths import ROOT
from robot.skills import RobotSkills

OUT = ROOT / "runs" / "test_agent_limits"


class Script:
    def __init__(self, *actions):
        self.actions, self.seen = list(actions), []

    async def next_action(self, obs, rules="", images=None):
        self.seen.append(obs)
        return self.actions.pop(0) if self.actions else A("finish", message="ok")


def A(skill, **kw):
    return OperatorAction(skill=skill, reason=kw.pop("reason", "test"), **kw)


def records():
    return [json.loads(x) for f in sorted((OUT / "agent").glob("*.jsonl")) for x in f.read_text().splitlines()]


async def main():
    shutil.rmtree(OUT, ignore_errors=True)
    be = OfflineBackend()
    be.cfg["memory"] = {**be.cfg["memory"], "dir": str(OUT / "memory")}
    be.cfg["schedule"] = {**be.cfg["schedule"], "db": str(OUT / "schedules.db")}
    sk = RobotSkills(be, llm=None, log=lambda *a: None)
    logs: list[str] = []

    # 1. tool 裡的程式錯誤
    async def broken():
        return {}["no such key"]
    sk.skills["schedule"].list_schedules = broken
    p = Script(A("list_schedules"), A("finish", message="不應該走到這"))
    ag = RobotAgent(sk, p, {"log_dir": str(OUT / "agent")}, log=lambda *a: logs.append(" ".join(map(str, a))))
    events = []
    ag.on_event = events.append
    r = await ag.handle("現在有哪些排程？")
    assert r.status == "stopped" and "程式出錯" in r.message and "KeyError" in r.message, r
    assert len(r.steps) == 1 and not r.steps[0].ok and r.steps[0].result.startswith("INTERNAL ERROR"), r.steps
    assert len(p.seen) == 1, "出錯後不再問模型"
    assert ag.turns[-1].request == "現在有哪些排程？" and ag.turns[-1].outcome.startswith("stopped")
    assert records()[-1]["request"] == "現在有哪些排程？" and records()[-1]["status"] == "stopped"
    assert [e["type"] for e in events][-2:] == ["error", "turn_end"], [e["type"] for e in events]
    assert any("Traceback" in x for x in logs), "完整的錯誤印在 log 裡，給開發的人查"
    del sk.skills["schedule"].list_schedules
    print("  ✅ tool 程式出錯：記成失敗的一步、這句話停下來；照樣寫紀錄、進對話記憶、網頁時間軸收尾")

    # 2. 對話記憶上限
    p = Script()
    ag = RobotAgent(sk, p, {"log_dir": str(OUT / "agent"), "max_earlier_turns": 2}, log=lambda *a: None)
    for i in range(4):
        await ag.handle(f"第 {i} 句")
    assert [t.request for t in ag.turns] == ["第 2 句", "第 3 句"], ag.turns
    assert [t.request for t in p.seen[-1].earlier_turns] == ["第 1 句", "第 2 句"], p.seen[-1].earlier_turns
    assert max(len(o.earlier_turns) for o in p.seen) == 2
    print("  ✅ 對話記憶只留最近 max_earlier_turns 句（這裡設 2），送給模型的也只有這些")
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

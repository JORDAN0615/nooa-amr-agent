"""排程：cron 解析、下一次時間、排程 tools、到點時跑或跳過（2026-12-03）。

不連車、不開 UI server：ScheduleRunner 的「能不能跑」「開始跑」換成測試自己的。
執行：uv run python -m robot.test.test_scheduler
"""
import asyncio
import shutil
import time
from datetime import datetime
from pathlib import Path

from robot.agent import RobotSkills
from robot.backend import RobotError
from robot.scheduler import Cron, CronError, ScheduleRunner, ScheduleStore
from robot.skills.base import Turn

OUT = Path("runs/test_scheduler")


def ts(*a) -> float:
    return datetime(*a).timestamp()


def hm(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%a %H:%M")


class FakeBe:
    def __init__(self):
        self.cfg = {"schedule": {"db": str(OUT / "schedules.db"), "min_interval_min": 30}}


async def main():
    shutil.rmtree(OUT, ignore_errors=True)

    # 1. cron：上班時間每 3 小時（週一到週五 9、12、15、18 點）；2026-12-04 是週五
    c = Cron("0 9-18/3 * * 1-5")
    nxt = [hm(t) for t in c.next_times(ts(2026, 12, 4, 16, 30), 4)]
    assert nxt == ["Fri 18:00", "Mon 09:00", "Mon 12:00", "Mon 15:00"], nxt
    assert hm(c.next_after(ts(2026, 12, 4, 9, 0))) == "Fri 12:00", "整點那一刻不算「之後」"
    assert [hm(t) for t in Cron("30 17 * * *").next_times(ts(2026, 12, 5, 18, 0), 2)] == ["Sun 17:30", "Mon 17:30"]
    assert hm(Cron("0 9 * * 7").next_after(ts(2026, 12, 4, 0, 0))) == "Sun 09:00", "7 = 週日"
    # 日和星期都指定：任一個符合（每月 1 號或週一）
    t = Cron("0 8 1 * 1").next_times(ts(2026, 11, 28, 0, 0), 3)
    assert [datetime.fromtimestamp(x).strftime("%m-%d") for x in t] == ["11-30", "12-01", "12-07"], t
    for bad in ("0 9 * *", "61 * * * *", "0 25 * * *", "0 9-18/0 * * *", "0 9 * * mon", "0 18-9 * * *"):
        try:
            Cron(bad)
            raise AssertionError(bad)
        except CronError:
            pass
    assert Cron("0 0 31 2 *").next_after(time.time()) is None
    assert Cron("*/10 * * * *").min_gap_min(time.time()) == 10
    print("  ✅ cron：上班時間每 3 小時、每天、週日 = 7、日或星期、錯的格式都擋")

    # 2. 排程 tools
    sk = RobotSkills(FakeBe(), llm=None, locator=object(), log=lambda *a: None)
    chk = lambda **a: sk.check("schedule_task", a, Turn())
    assert chk(job="inspection", cron="0 9-18/3 * * 1-5", prompt="執行巡檢 inspection") is None
    assert "every 10 min" in chk(job="x", cron="*/10 * * * *", prompt="look")
    assert "bad cron" in chk(job="x", cron="every 3 hours", prompt="look")
    assert "never runs" in chk(job="x", cron="0 0 31 2 *", prompt="look")
    assert "no spaces" in chk(job="my job", cron="0 9 * * *", prompt="look")
    assert chk(job="巡檢", cron="0 9 * * *", prompt="look") is None, "中文名稱可以"
    out = await sk.schedule_task(job="inspection", cron="0 9-18/3 * * 1-5", prompt="執行巡檢 inspection")
    assert out.startswith("saved new schedule 'inspection'") and out.split("next runs: ")[1].count("/") == 3, out
    out = await sk.schedule_task(job="inspection", cron="0 9-18/3 * * 1-5", prompt="執行巡檢 inspection 2")
    assert out.startswith("updated"), out
    await sk.schedule_task(job="note204", cron="30 17 * * *", prompt="去 204 記一下有沒有人")
    out = await sk.list_schedules()
    assert "'inspection'" in out and "'note204'" in out and "next " in out, out
    assert (await sk.pause_schedule(job="note204")) == "schedule 'note204' paused"
    assert "PAUSED" in await sk.list_schedules()
    assert "resumed; next run" in await sk.resume_schedule(job="note204")
    try:
        await sk.delete_schedule(job="nope")
        raise AssertionError("should fail")
    except RobotError as e:
        assert "schedules: ['inspection', 'note204']" in str(e), e
    print("  ✅ 排程 tools：新增（回傳接下來 3 次）、同名覆蓋、列出、暫停、恢復、檢查格式和最短間隔")

    # 3. 到點：可以跑就跑，忙就跳過並記原因；暫停的不跑；一個 tick 內只跑一次；不補跑
    store = sk.skills["schedule"].store
    busy = {"why": None}
    started = []

    async def fake_turn(job):
        await asyncio.sleep(0.05)
        return "done", f"ran {job.prompt}"

    def start(job):
        started.append(job.name)
        busy["why"] = f"busy with {job.name}"                     # 跟 UI server 一樣：開始跑就算在忙
        return asyncio.ensure_future(fake_turn(job))

    logs = []
    runner = ScheduleRunner(store, lambda: busy["why"], start, log=logs.append)
    mon9 = ts(2026, 12, 7, 9, 0)
    ids = runner.tick(mon9 - 20, mon9 + 1)                          # 週一 9:00 到點
    assert started == ["inspection"] and len(ids) == 1, started
    await asyncio.gather(*runner.tasks)
    r = store.runs("inspection", 1)[0]
    assert r["status"] == "done" and r["message"] == "ran 執行巡檢 inspection 2" and r["ended"], r

    busy["why"] = "busy with 操作員的指令"
    runner.tick(mon9 + 3 * 3600 - 20, mon9 + 3 * 3600 + 1)          # 12:00 到點但在忙
    r = store.runs("inspection", 1)[0]
    assert r["status"] == "skipped" and r["message"] == "busy with 操作員的指令", r
    busy["why"] = None

    # 17:30 和不存在的時間：note204 到點；同時有兩個到點時，第二個看得到第一個在忙
    await sk.schedule_task(job="also1730", cron="30 17 * * *", prompt="look")
    started.clear()
    t1730 = ts(2026, 12, 7, 17, 30)
    runner.tick(t1730 - 20, t1730 + 1)
    assert started == ["note204"], started
    assert store.runs("also1730", 1)[0]["status"] == "skipped" and "busy with note204" in store.runs("also1730", 1)[0]["message"]
    await asyncio.gather(*runner.tasks)
    busy["why"] = None

    # 暫停的不跑；tick 之間錯過很多次也只跑一次（不補跑）
    await sk.pause_schedule(job="note204")
    await sk.delete_schedule(job="also1730")
    started.clear()
    runner.tick(ts(2026, 12, 7, 0, 0), ts(2026, 12, 9, 23, 0))      # 錯過三天
    assert started == ["inspection"], started
    await asyncio.gather(*runner.tasks)
    busy["why"] = None
    started.clear()
    runner.tick(t1730 + 60, t1730 + 120)                             # 這段時間沒有到點的
    assert started == []
    assert "skipped" in await sk.list_schedules(), "跳過的紀錄看得到"
    print("  ✅ 到點：可以跑就跑、在忙就跳過記原因、同時到點的第二個跳過、暫停不跑、錯過的不補跑")

    # 4. 開始跑就失敗（例如 agent 不見了）：記成 failed
    def boom(job):
        raise RuntimeError("agent gone")
    await sk.resume_schedule(job="note204")
    r2 = ScheduleRunner(store, lambda: None, boom, log=logs.append)
    r2.tick(t1730 - 20, t1730 + 1)
    assert store.runs("note204", 1)[0]["status"] == "failed"
    store.close()

    # 5. UI server：排程那句話第一步模型就逾時（什麼都沒做）→ 10 秒後重試一次；做過事或按了停就不重試
    from types import SimpleNamespace
    from frontend.server import App

    class FakeAgent:
        def __init__(self, results):
            self.results, self.calls, self._stop = results, 0, asyncio.Event()

        async def handle(self, text):
            self.calls += 1
            status, nsteps = self.results.pop(0)
            steps = [SimpleNamespace(skill="patrol")] * nsteps + [SimpleNamespace(skill="finish")] * (status == "done")
            return SimpleNamespace(status=status, message=f"{status} {nsteps}", steps=steps, final={}, seconds=1.0)

    job = SimpleNamespace(name="inspection", prompt="執行巡檢 inspection")
    for results, calls, final in ((
            [("stopped", 0), ("done", 1)], 2, "done"),              # 逾時 → 重試成功
            ([("stopped", 0), ("stopped", 0)], 2, "stopped"),        # 重試也逾時 → 只重試一次
            ([("stopped", 1)], 1, "stopped"),                        # 已經做了一步（例如被停）→ 不重試
            ([("done", 1)], 1, "done")):
        app = App(SimpleNamespace(dry_run=False, url=None))
        app.agent = FakeAgent(results)
        status, message = await app._scheduled_turn(job, retry_s=0.01)
        assert (app.agent.calls, status) == (calls, final), (results, app.agent.calls, status, message)
    app = App(SimpleNamespace(dry_run=False, url=None))
    app.agent = FakeAgent([("stopped", 0), ("done", 1)])
    app.agent._stop.set()                                            # 有人按了停
    assert (await app._scheduled_turn(job, retry_s=0.01))[0] == "stopped" and app.agent.calls == 1
    print("  ✅ 排程那句話模型逾時、什麼都沒做 → 重試一次；做過事、按了停 → 不重試")

    # 6. 從別的目錄啟動：排程庫、記憶庫還是在專案的 runs/ 底下（沒有參數可以改到別處）
    import os
    import tempfile
    from robot.memory import MemoryStore
    from robot.paths import ROOT
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            s = ScheduleStore.from_cfg({"db": "runs/test_scheduler/anchored.db"})
            m = MemoryStore.from_cfg({"dir": "runs/test_scheduler/anchored_mem"})
            assert s.path == ROOT / "runs/test_scheduler/anchored.db" and s.path.exists(), s.path
            assert m.root == ROOT / "runs/test_scheduler/anchored_mem" and (m.root / "memory.db").exists(), m.root
            assert not (Path(d) / "runs").exists(), "不該寫在啟動的目錄"
            s.close()
            m.close()
        finally:
            os.chdir(here)
    assert "state_dir" not in App.__dict__ and "_state_dir" not in App.__dict__
    print("  ✅ 從別的目錄啟動：排程庫、記憶庫還是在專案的 runs/ 底下")
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

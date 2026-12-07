"""中斷、斷線、急停：Python 這邊停下來時，車上的 Nav2 也要停；連線斷了要馬上知道。

1. 開到一半被中斷（Ctrl-C／操作員說停）→ 取消 Nav2 目標，車子不能自己繼續開。
2. 原地轉、直走到一半被中斷 → 送取消（rosbridge 的 cancel_action_goal ＋ cancel_goal 服務），車停在當下。
3. 急停鎖住時 shift 也拒絕（以前只有導航、轉向、跟隨會檢查）。
4. 車子當機／WiFi 斷（不正常斷線）→ 等回應的呼叫馬上失敗，不是等到各自的逾時；導航中斷線也馬上回報。
5. UI server 的 E-STOP 還在送的途中有人按了解除 → 不會再鎖回去，網頁也顯示已解除。

只連假車（robot/fake_rosbridge.py）。執行：uv run python -m robot.test.test_interrupt
"""
import asyncio
import json
import shutil
import time
from types import SimpleNamespace

from robot.backend import RobotError
from robot.fake_rosbridge import serve
from robot.paths import ROOT
from robot.ros2_backend import Ros2Backend

PORT = 9202
URL = f"ws://127.0.0.1:{PORT}"
OUT = ROOT / "runs" / "test_interrupt"


async def interrupt_after(coro, wait_s: float) -> None:
    """跑 coro，wait_s 秒後取消（等同操作員說停）。"""
    t = asyncio.create_task(coro)
    await asyncio.sleep(wait_s)
    t.cancel()
    try:
        await t
    except asyncio.CancelledError:
        pass


async def main():
    shutil.rmtree(OUT, ignore_errors=True)
    fake, server, task = await serve(PORT, drive_speed=0.5)
    try:
        async with Ros2Backend(url=URL) as be:
            be.cfg["bounds"] = {"x_min": -5.0, "x_max": 20.0, "y_min": -10.0, "y_max": 10.0}
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(1.5)

            # 1. 導航
            nav = asyncio.create_task(be.navigate_pose(10.0, 0.0, 0.0))
            while not any(s == 2 for s in fake.goals.values()):
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.3)
            nav.cancel()                                   # 等同 asyncio.run 收到 Ctrl-C
            try:
                await nav
            except asyncio.CancelledError:
                pass
            await asyncio.sleep(0.3)
            assert list(fake.goals.values()) == [5], fake.goals     # 5 = CANCELED
            x = fake.x
            await asyncio.sleep(0.5)
            assert abs(fake.x - x) < 1e-6 and fake.x < 9, fake.x    # 車子停了，沒有繼續開
            print(f"  ✅ 開到一半中斷 → 目標被取消，車子停在 x={fake.x:.2f}，沒有繼續開到 10")

            # 2. 原地轉 90°（假車 45°/s，要 2 s），0.5 s 時中斷
            fake.spin_rate_dps = 45.0
            yaw0 = fake.yaw
            await interrupt_after(be.spin(90), 0.5)
            await asyncio.sleep(0.2)
            yaw1 = fake.yaw
            await asyncio.sleep(0.6)
            assert abs(fake.yaw - yaw1) < 1e-6, "取消後不能再轉"
            assert 5 < yaw1 - yaw0 < 60, (yaw0, yaw1)
            assert ("service", "/spin") in fake.action_cancels and any(k == "op" for k, _ in fake.action_cancels), \
                fake.action_cancels
            print(f"  ✅ 原地轉到一半中斷 → 送了取消，車停在轉了 {yaw1 - yaw0:.0f}° 的地方（不是轉完 90°）")

            # 直走 0.3 m（假車 0.2 m/s，要 1.5 s），0.4 s 時中斷
            fake.shift_speed_mps = 0.2
            fake.action_cancels.clear()
            x0 = fake.x
            await interrupt_after(be.shift(0.3), 0.4)
            await asyncio.sleep(0.2)
            x1 = fake.x
            await asyncio.sleep(0.6)
            assert abs(fake.x - x1) < 1e-6 and 0.01 < x1 - x0 < 0.25, (x0, x1)
            assert ("service", "/drive_on_heading") in fake.action_cancels, fake.action_cancels
            print(f"  ✅ 直走到一半中斷 → 送了取消，只走了 {x1 - x0:.2f} m（不是 0.3 m）")

            # 3. 急停鎖住時 shift 拒絕
            be.estopped = True
            n = len(fake.shifts)
            try:
                await be.shift(0.1)
                raise AssertionError("急停時 shift 應該被拒絕")
            except RobotError as e:
                assert "Emergency stop" in str(e)
            assert len(fake.shifts) == n, "什麼都沒送到車上"
            be.estop_release()
            print("  ✅ 急停鎖住時 shift 被拒絕，什麼都沒送")

        # 4. 不正常斷線：等回應的呼叫馬上失敗
        async with Ros2Backend(url=URL) as be:
            spin = asyncio.create_task(be.spin(90))
            await asyncio.sleep(0.4)
            fake.drop_connections()
            t0 = time.monotonic()
            try:
                await spin
                raise AssertionError("斷線後 spin 應該失敗")
            except RobotError as e:
                assert "connection closed" in str(e), e
            waited = time.monotonic() - t0
            assert waited < 1.0, f"等了 {waited:.1f} s（以前要等到 spin 的逾時 15 s）"
            assert not be.ros.alive
            try:
                await be.ros.call_service("/rosapi/nodes", "rosapi/srv/Nodes", {})
                raise AssertionError("斷線後還能送？")
            except RobotError as e:
                assert "connection closed" in str(e), e
            print(f"  ✅ 不正常斷線 → 在等的 spin {waited:.2f} s 內就失敗（不用等 15 s 逾時）；之後再送給 RobotError")
        fake.spin_rate_dps = 180.0

        async with Ros2Backend(url=URL) as be:
            be.cfg["bounds"] = {"x_min": -20.0, "x_max": 20.0, "y_min": -10.0, "y_max": 10.0}
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(1.5)
            n = len(fake.goals)
            nav = asyncio.create_task(be.navigate_pose(-10.0, 0.0, 0.0))
            while len(fake.goals) == n or 2 not in list(fake.goals.values())[n:]:
                await asyncio.sleep(0.05)
            fake.drop_connections()
            t0 = time.monotonic()
            try:
                await nav
                raise AssertionError("斷線後導航應該失敗")
            except RobotError as e:
                assert "Lost the connection" in str(e) and "may still be driving" in str(e), e
            waited = time.monotonic() - t0
            assert waited < 1.5, waited
            print(f"  ✅ 導航中斷線 → {waited:.2f} s 內回報，並說明車上的 Nav2 可能還在開、要人去看")

        # 5. UI server 的 E-STOP 送到一半被解除
        from frontend.server import App
        a = App(SimpleNamespace(dry_run=False, url=URL))
        a.on_log = lambda *parts: None
        make = a._make_agent

        def make_test_agent(*args, **kw):                  # agent 紀錄寫到測試資料夾
            ag = make(*args, **kw)
            ag.cfg["log_dir"] = str(OUT / "agent")
            return ag
        a._make_agent = make_test_agent
        try:
            assert await a.try_connect() and a.online
            pushed = []
            a.push = lambda msg, keep=True: pushed.append(msg)
            await a.estop()                                 # 正常：鎖住
            assert a.estopped and a.be.estopped and pushed[-1]["on"] is True
            a.estop_release()
            assert not a.estopped and not a.be.estopped and pushed[-1]["on"] is False

            e = asyncio.ensure_future(a.estop())            # 送零速度要 1.5 s；0.3 s 時按解除
            await asyncio.sleep(0.3)
            a.estop_release()
            await e
            assert not a.estopped and not a.be.estopped, "解除後不能被鎖回去"
            last = [m for m in pushed if m["type"] == "estop"][-1]
            assert last["on"] is False and "已解除" in last["text"], last
            print("  ✅ E-STOP 送到一半按解除 → 伺服器和連線都是解除狀態，網頁最後一則也是解除")
        finally:
            await a.stop()
        for f in (OUT / "agent").glob("*.jsonl"):
            assert not [json.loads(x) for x in f.read_text().splitlines()], "這裡沒有對話"
        print("全部通過")
    finally:
        task.cancel()
        server.close()


if __name__ == "__main__":
    asyncio.run(main())

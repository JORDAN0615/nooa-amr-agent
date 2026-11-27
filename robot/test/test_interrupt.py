"""開到一半被中斷（Ctrl-C）時，要取消 Nav2 的目標，不能讓車子自己繼續開。

執行：uv run python -m robot.test.test_interrupt
"""
import asyncio

from robot.fake_rosbridge import serve
from robot.ros2_backend import Ros2Backend

PORT = 9202


async def main():
    fake, server, task = await serve(PORT, drive_speed=0.5)
    try:
        async with Ros2Backend(url=f"ws://127.0.0.1:{PORT}") as be:
            be.cfg["bounds"] = {"x_min": -5.0, "x_max": 20.0, "y_min": -10.0, "y_max": 10.0}
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(1.5)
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
        print("全部通過")
    finally:
        task.cancel()
        server.close()


asyncio.run(main())

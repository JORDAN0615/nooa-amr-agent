"""guard 模式下 Perceptor 重啟後的開機 cuVGL（2026-12-08 AMR開發回報）：不能一直被當成「沒人要求的 cuVGL」擋著。

Perceptor 每次啟動，cuVGL 都會自己發一次位置給 cuVSLAM；那時 guard 還沒定位，會等 cuVSLAM 定位完才接受。
1. 開機定位：guard 還沒定位時 cuVGL 自己發 → cuVSLAM 說對上了 → guard 回報 localized＋ok → 健康，警告清掉
   （guard 還沒接受之前仍不健康）
2. 車子已經定位好，cuVGL 在背景自己配對到（guard 不會拿輪子比對，可能被「瞬移」）→ 照舊不健康，要重新定位
3. 開機定位但 cuVSLAM 定位失敗 → 就算 guard 說 ok 也不清

執行：uv run python -m robot.test.test_startup_vgl
"""
import asyncio

from robot.fake_rosbridge import serve
from robot.ros2_backend import Ros2Backend

PORT = 9250
URL = f"ws://127.0.0.1:{PORT}"
UNLOCALIZED = {"reason": "unlocalized", "tilt": 0.4, "localized": "False"}
OK = {"reason": "ok", "tilt": 0.4, "localized": "True"}


async def wait_health(be, ok: bool, s: float = 4.0) -> dict:
    for _ in range(int(s / 0.1)):
        h = be.localization_health()
        if h["ok"] == ok:
            return h
        await asyncio.sleep(0.1)
    return be.localization_health()


async def main():
    fake, server, task = await serve(PORT)
    fake.x, fake.y, fake.yaw = 1.0, -0.3, 30.0
    try:
        async with Ros2Backend(url=URL) as be:
            await asyncio.sleep(2.0)
            assert be.localization_health()["ok"], be.localization_health()

            # 1. Perceptor 重啟：guard 還沒定位，cuVGL 自己發位置 → cuVSLAM 定位成功 → guard 接受
            fake.health = dict(UNLOCALIZED)
            await asyncio.sleep(1.5)
            await fake.answer_vgl()
            await asyncio.sleep(1.0)                       # cuVSLAM 0.3 s 後 Successfully localized
            h = be.localization_health()
            assert not h["ok"] and "nobody here asked" in h["why"], h        # guard 還沒接受：不健康
            fake.health = dict(OK)
            h = await wait_health(be, True)
            assert h["ok"] and be._vgl_unexpected is None, h
            assert any("startup cuVGL pose" in x for x in be.log), be.log[-5:]
            print("  ✅ 開機定位（guard 還沒定位時 cuVGL 自己發）：cuVSLAM 對上、guard 接受後就健康，不會一直擋著")

            # 2. 車子已經定位好，cuVGL 在背景自己配對到 → 照舊擋著
            await fake.answer_vgl()
            await asyncio.sleep(2.5)                       # cuVSLAM 對上、guard 也回報 ok 好幾次
            h = be.localization_health()
            assert not h["ok"] and "nobody here asked" in h["why"], h
            assert not be._vgl_unexpected_startup
            be.clear_unexpected_vgl()                      # 等於走完一次重新定位
            print("  ✅ 定位好之後 cuVGL 在背景自己配對到：照舊不健康（要重新定位，有合理性檢查）")

            # 3. 開機定位但 cuVSLAM 定位失敗 → guard 說 ok 也不清
            fake.health = dict(UNLOCALIZED)
            await asyncio.sleep(1.5)
            fake.vgl_slam_log = False                      # cuVSLAM：Failed to localize
            await fake.answer_vgl()
            await asyncio.sleep(1.0)
            fake.health = dict(OK)
            await asyncio.sleep(2.5)
            h = be.localization_health()
            assert not h["ok"] and "nobody here asked" in h["why"], h
            print("  ✅ 開機定位但 cuVSLAM 沒對上：guard 說 ok 也不清，要重新定位")
    finally:
        task.cancel()
        server.close()
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

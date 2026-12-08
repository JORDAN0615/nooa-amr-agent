"""guard 不收 SLAM（jump／tilt）時只靠輪子繼續開（2026-12-08 Jordan：jump 不要馬上停）。

perceptor.yaml localization_health.wheel_only：預算 3 m（今天實車：走 3 m 九成誤差 < 0.16 m、< 4°）。
1. 停著時 guard 報 jump → 照樣健康，why 說只靠輪子、用了多少；log 記一次
2. 預算內（2 m）照樣能導航到目標
3. 再開超過預算 → 途中停車、取消目標，錯誤說預算用完
   guard 狀態的 wheel_only_m 比我們自己算的長 → 用 guard 的
4. guard 恢復 ok → 不再是只靠輪子；重新定位的驗證不接受只靠輪子
5. reason=tilt（SLAM 傾斜 35°）也一樣可以只靠輪子
6. SLAM 被拒之前就已經把位置帶歪（guard 留著的位置跟「出事前錨點＋輪子」差 1 m）→ 不健康，要重新定位

執行：uv run python -m robot.test.test_wheel_only
"""
import asyncio
import math

from robot.backend import RobotError
from robot.fake_rosbridge import serve
from robot.ros2_backend import Ros2Backend

PORT = 9251
URL = f"ws://127.0.0.1:{PORT}"
OK = {"reason": "ok", "tilt": 0.4, "localized": "True"}
JUMP = {"reason": "jump", "tilt": 0.4, "localized": "True"}


def goals(fake):
    return [m for t, m in fake.received if t == "/goal_pose" or "navigate_to_pose" in t]


async def main():
    fake, server, task = await serve(PORT, drive_speed=1.0)
    fake.x, fake.y, fake.yaw = 0.0, 0.0, 0.0
    fake.set_reported(*fake.true_pose())
    try:
        async with Ros2Backend(url=URL) as be:
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(7.0)                           # 先累積 5 s 以上的可信錨點
            assert be.localization_health()["ok"], be.localization_health()

            # 1. 停著時 guard 報 jump
            fake.health = dict(JUMP)
            await asyncio.sleep(1.5)
            h = be.localization_health()
            assert h["ok"] and h["wheel_only"]["m"] < 0.05, h
            assert "wheel odometry only" in h["why"] and "3.0 m" in h["why"], h["why"]
            assert sum("continuing on wheel odometry only" in x for x in be.log) == 1, be.log[-5:]
            print("  ✅ guard 報 jump（停著）→ 照樣健康，說明只靠輪子、預算用了多少；log 記一次")

            # 2. 預算內照樣開得過去
            await be.navigate_pose(1.8, 0.0, 0.0)
            assert math.dist((fake.x, fake.y), (1.8, 0.0)) < 0.15, (fake.x, fake.y)
            h = be.localization_health()
            assert h["ok"] and 1.5 < h["wheel_only"]["m"] < 2.2, h
            print(f"  ✅ 只靠輪子開了 {h['wheel_only']['m']:.1f} m 到目標（預算 3 m 內）")

            # 3. 超過預算 → 途中停車
            try:
                await be.navigate_pose(4.5, 0.0, 0.0)
                raise AssertionError("超過預算還開到了")
            except RobotError as e:
                msg = str(e)
            assert "budget used up" in msg and "Goal cancelled" in msg, msg
            assert fake.x < 3.6, fake.x                        # 1.8 + 1.2 m 左右就該停
            print(f"  ✅ 超過 3 m 預算 → 在 x={fake.x:.1f} 停車、取消目標：{msg[:90]}…")

            # 3b. guard 也回報 wheel_only_m（從最後一次接受 SLAM 起算，可能比我們自己算的長）→ 取大的
            await asyncio.sleep(1.0)
            fake.health = dict(JUMP, wheel_only_m="3.40")
            await asyncio.sleep(1.5)
            h = be.localization_health()
            assert not h["ok"] and "3.4 m > 3.0 m" in h["why"], h
            print("  ✅ guard 的 wheel_only_m（3.4 m）比我們算的長 → 用 guard 的，超過預算")

            # 4. guard 恢復 → 不再只靠輪子；驗證不接受只靠輪子
            fake.health = dict(OK)
            await asyncio.sleep(1.5)
            h = be.localization_health()
            assert h["ok"] and "wheel_only" not in h, h
            print("  ✅ guard 恢復 ok → 回到正常（不是只靠輪子）")

            # 5. tilt 也一樣
            await asyncio.sleep(6.0)                           # 新的可信錨點
            fake.health = {"reason": "tilt", "tilt": 35.0, "localized": "True"}
            await asyncio.sleep(1.5)
            h = be.localization_health()
            assert h["ok"] and h["wheel_only"]["reason"] == "tilt", h
            fake.health = dict(OK)
            await asyncio.sleep(1.5)
            assert "wheel_only" not in be.localization_health()
            print("  ✅ reason=tilt（SLAM 傾斜 35°）→ 也可以只靠輪子")

            # 6. SLAM 被拒之前就已經把位置帶歪 → 不能只靠輪子
            await asyncio.sleep(6.0)
            x, y, yaw = fake.reported_pose()
            fake.set_reported(x + 1.0, y, yaw)                 # guard 先收了歪掉的 SLAM（map->odom 移 1 m）
            await asyncio.sleep(0.5)
            fake.health = dict(JUMP)                           # 接著才判 jump
            await asyncio.sleep(6.5)                           # 等 drift 視窗過去，只剩這個檢查
            h = be.localization_health()
            assert not h["ok"] and "from the last trusted pose" in h["why"], h
            print("  ✅ guard 留著的位置跟出事前錨點＋輪子差 1 m → 不健康，要重新定位")
    finally:
        task.cancel()
        server.close()
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

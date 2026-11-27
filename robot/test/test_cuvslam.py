"""cuVSLAM 定位（收到 cuVGL 提示後）相關的測試：慢、被打斷會卡死、卡住要交給人。

假 Perceptor 照真車行為：一次處理一個提示、沒有逾時；定位途中收到 set_slam_pose 就永遠卡住。
執行：uv run python -m robot.test.test_cuvslam
"""
import asyncio

from robot.backend import RobotError
from robot.fake_rosbridge import serve
from robot.localization import LocalizationService, RelocalizationPolicy, recover_localization
from robot.recovery_agent import RecoveryAction, agentic_recover
from robot.ros2_backend import Ros2Backend

PORT = 9195
URL = f"ws://127.0.0.1:{PORT}"


class Never:
    """不該被問到的決策者。"""
    async def decide(self, obs, image_path):
        raise AssertionError("cuVSLAM 卡住時不應該再問 agent")


async def fresh(fake, be):
    fake.vgl_offsets, fake.vgl_count = [(0.0, 0.0, 0.0)], 0
    fake.cuvslam_delay_s = 0.3
    await asyncio.sleep(0.5)
    fake.set_reported(*fake.true_pose())
    be.reset_drift_history()
    be.clear_unexpected_vgl()
    await asyncio.sleep(1.5)


async def main():
    fake, server, task = await serve(PORT)
    fake.x, fake.y, fake.yaw = 1.02, -0.31, -113.0
    fake.vgl_delay_s = 0.3
    log = lambda *a: None
    try:
        async with Ros2Backend(url=URL) as be:
            cfg = be.cfg["relocalization"]
            cfg.update(verify_watch_s=1, vgl_timeout_s=1.5, max_auto_per_window=99, cuvslam_stuck_s=12,
                       cuvslam_start_s=2)
            cfg["scan"].update(settle_s=0.3, vgl_timeout_s=1.5)
            svc = LocalizationService(be)
            await svc.start()
            policy = RelocalizationPolicy(cfg)
            await asyncio.sleep(2.0)

            # 1. cuVSLAM 慢（8 s，以前只等 6 s 會判定沒確認）→ 等到結果，照常套用
            fake.cuvslam_delay_s = 8.0
            r = await agentic_recover(be, svc, policy, Never(), log)
            assert r.accepted, r
            assert not fake.cuvslam_hung
            print("  ✅ cuVSLAM 定位花 8 s：等到它的結果，照常套用（以前只等 6 s 會被擋下）")
            await fresh(fake, be)

            # 2. 檢查沒過要還原時，cuVSLAM 還在定位 → 等它結束才送 /initialpose，不會把它卡死
            fake.vgl_offsets = [(3.0, 0.0, 0.0)]          # 誤配對：plausible 會擋下
            fake.cuvslam_delay_s = 3.0
            r = await recover_localization(be, svc, policy, log)
            assert not r.accepted and not fake.cuvslam_hung, (r, fake.cuvslam_hung)
            assert be.cuvslam_stuck() is None
            print("  ✅ 要還原位置時 cuVSLAM 還在定位：等它結束才還原，cuVSLAM 沒有被打斷卡死")
            await fresh(fake, be)

            # 3. cuVSLAM 被打斷卡死（舊程式的情況）→ 偵測到卡住，不再嘗試，直接交給人
            fake.cuvslam_delay_s = 2.0
            fake.trigger_vgl()                             # 有人觸發 cuVGL → cuVSLAM 開始定位
            while not fake.cuvslam_busy:
                await asyncio.sleep(0.05)
            await be.ros.publish("/initialpose", "geometry_msgs/msg/PoseWithCovarianceStamped", {
                "header": {"frame_id": "map"}, "pose": {"pose": {"position": {"x": fake.x, "y": fake.y, "z": 0.0},
                "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}}}})   # 舊程式會做的事：定位途中套用
            await asyncio.sleep(3.0)
            assert fake.cuvslam_hung
            try:
                await svc.apply(svc.current_pose())
                raise AssertionError("cuVSLAM 在定位時不應該套用")
            except RobotError as e:
                assert "still localizing" in str(e), e
            await asyncio.sleep(10.0)                      # 超過 cuvslam_stuck_s
            assert "restart Perceptor" in (be.cuvslam_stuck() or ""), be.cuvslam_stuck()
            r = await agentic_recover(be, svc, policy, Never(), log)
            assert not r.accepted and "restart Perceptor" in r.reason and fake.spins == [], r
            try:
                await recover_localization(be, svc, policy, log)
                raise AssertionError("固定流程也應該拒絕")
            except RobotError as e:
                assert "restart Perceptor" in str(e), e
            print("  ✅ cuVSLAM 被打斷卡死：不准在它定位時套用；超過 30 s 判定卡住 → agent 和固定流程都直接交給人（重啟 Perceptor）")

        # 4. 新開的程式不知道之前卡住：cuVGL 送出位置後 cuVSLAM 沒開始定位 → 也判定卡住
        fake2, server2, task2 = await serve(PORT + 1)
        fake2.x, fake2.y, fake2.yaw = 1.02, -0.31, -113.0
        fake2.vgl_delay_s = 0.3
        fake2.cuvslam_responsive = False
        try:
            async with Ros2Backend(url=f"ws://127.0.0.1:{PORT + 1}") as be2:
                be2.cfg["relocalization"]["cuvslam_start_s"] = 2
                await asyncio.sleep(1.0)
                assert be2.cuvslam_stuck() is None
                fake2.trigger_vgl()
                await asyncio.sleep(3.5)
                msg = be2.cuvslam_stuck() or ""
                assert "did not start localizing" in msg, msg
            print("  ✅ 新開的程式：cuVGL 送出位置後 cuVSLAM 沒開始定位 → 判定卡住")
        finally:
            task2.cancel()
            server2.close()
        print("全部通過")
    finally:
        task.cancel()
        server.close()


asyncio.run(main())

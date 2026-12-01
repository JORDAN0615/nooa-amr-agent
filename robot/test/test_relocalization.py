"""自動重新定位的測試（假 Perceptor，不用 LLM、不用真車）。

執行：uv run python -m robot.test.test_relocalization
"""
import asyncio
import math

from robot.backend import RobotError
from robot.fake_rosbridge import serve
from robot.localization import LocalizationService, RelocalizationPolicy
from robot.ros2_backend import Ros2Backend

PORT = 9192
URL = f"ws://127.0.0.1:{PORT}"


def near_true(fake, be, tol_m=0.05, tol_deg=2.0):
    p = be._pose()
    tx, ty, th = fake.x, fake.y, fake.yaw
    dyaw = abs((p["yaw"] - th + 180) % 360 - 180)
    return math.hypot(p["x"] - tx, p["y"] - ty) <= tol_m and dyaw <= tol_deg, (p, (tx, ty, th))


async def main():
    fake, server, task = await serve(PORT)
    fake.x, fake.y, fake.yaw = 1.02, -0.31, -113.0
    try:
        async with Ros2Backend(url=URL) as be:
            cfg = be.cfg["relocalization"]
            cfg.update(verify_watch_s=2, vgl_timeout_s=3, vgl_search_wait_s=2, max_auto_per_window=99)
            svc = LocalizationService(be)
            await svc.start()
            policy = RelocalizationPolicy(cfg)
            log = lambda *a: None
            await asyncio.sleep(2.0)
            assert be.localization_health()["ok"], be.localization_health()

            # 1. 累積偏移：guard 一直回報 ok，但 map->odom 在 4 s 內轉了 46°
            drift = asyncio.create_task(fake.start_drift(46, 4.0))
            for _ in range(40):
                await asyncio.sleep(0.1)
                h = be.localization_health()
                if not h["ok"]:
                    break
            assert not h["ok"] and "map->odom moved" in h["why"], h
            assert fake.health["reason"] == "ok", "測試前提：guard 自己沒發現"
            await drift
            d = be.dead_reckoned_pose()
            dp = d["pose"]
            assert math.hypot(dp["x"] - fake.x, dp["y"] - fake.y) < 0.05 and \
                abs((dp["yaw_deg"] - fake.yaw + 180) % 360 - 180) < 2, (d, fake.x, fake.y, fake.yaw)
            print("  ✅ guard 回報 ok 時，仍偵測到累積偏移；推算位置用的是偏移前的錨點")

            # 2. 正常情況：VGL 兩次一致、跟 cuVSLAM 一致、在合理範圍 → 套用並驗證
            r = await recover(be, svc, policy, log)
            assert r.accepted, r
            ok, info = near_true(fake, be)
            assert ok and be.localization_health()["ok"], (info, be.localization_health())
            print("  ✅ 檢查全過：自動套用 cuVGL，位置回到真實位置、定位健康")

            await asyncio.sleep(1.5)                   # 累積新的健康錨點

            # 3. 今天 01:54 那種誤配對：兩次一致、cuVSLAM 也同意，但跟推算位置差 2.2 m / 40°
            fake.vgl_offsets = [(1.6, 1.5, 40.0)]
            r = await recover(be, svc, policy, log)
            gate = {g.name: g for g in r.gates}
            assert not r.accepted and not gate["plausible"].passed and gate["vgl_consistent"].passed, r
            ok, info = near_true(fake, be)
            assert ok, info
            print("  ✅ 一致但不合理的誤配對（2.2 m / 40°）：拒絕，並還原到推算位置")

            await asyncio.sleep(1.5)

            # 4. 兩次結果不一致
            fake.vgl_offsets = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)]
            fake.vgl_count = 0
            r = await recover(be, svc, policy, log)
            gate = {g.name: g for g in r.gates}
            assert not r.accepted and not gate["vgl_consistent"].passed, r
            assert near_true(fake, be)[0]
            print("  ✅ 兩次 cuVGL 結果差 0.5 m：拒絕並還原")

            await asyncio.sleep(1.5)

            # 5. cuVSLAM 沒有回報 Successfully localized
            fake.vgl_offsets = [(0.0, 0.0, 0.0)]
            fake.vgl_slam_log = False
            r = await recover(be, svc, policy, log)
            assert not r.accepted and not {g.name: g for g in r.gates}["vgl_vs_cuvslam"].passed, r
            fake.vgl_slam_log = True
            print("  ✅ cuVSLAM 沒有確認：拒絕")

            await asyncio.sleep(1.5)

            # 6. cuVGL 一直配對不到：拒絕；而且它還在背景找 → 不准開車
            fake.vgl_respond = False
            r = await recover(be, svc, policy, log)
            assert not r.accepted and "vgl_consistent" in r.reason and "STILL searching" in r.reason, r
            await asyncio.sleep(0.6)
            h = be.localization_health()
            assert not h["ok"] and "still searching" in h["why"], h
            print("  ✅ cuVGL 配對不到：拒絕並停著；它仍在背景找，健康檢查不讓車子出發")
            # 6b. 之後它在背景自己配對成功（沒有人在等）→ 視為非預期結果，仍然不健康，要重新定位
            fake.vgl_respond = True
            await asyncio.sleep(1.5)
            h = be.localization_health()
            assert not h["ok"] and "nobody here asked" in h["why"], h
            await asyncio.sleep(1.5)
            r = await recover(be, svc, policy, log)
            assert r.accepted and be.localization_health()["ok"], (r, be.localization_health())
            print("  ✅ 背景的 cuVGL 結果事後才到：判定不健康；走一次重新定位後恢復")

            await asyncio.sleep(1.5)

            # 6c. 第一次逾時、但車子停著再等一下就配對到：照常檢查並套用
            fake.vgl_delay_s = 4.0             # 逾時 3 s，再等 2 s 內會到
            async def fast_again():
                await asyncio.sleep(4.5)
                fake.vgl_delay_s = 0.5
            asyncio.create_task(fast_again())
            r = await recover(be, svc, policy, log)
            assert r.accepted and len(r.candidates) == 3, r
            assert near_true(fake, be)[0]
            print("  ✅ cuVGL 逾時後仍在找：車子停著等到結果，照常檢查後套用")

            # 7. 車子在動（沒有導航目標也一樣）：不觸發
            fake.v = 0.3
            try:
                await svc.wait_still(timeout=1.5)
                raise AssertionError("車子在動時不應該觸發 cuVGL")
            except RobotError:
                pass
            fake.v = 0.0
            print("  ✅ 車子在動時不觸發 cuVGL")

            # 8. 次數上限
            policy.cfg["max_auto_per_window"] = len(policy.history)
            try:
                await recover(be, svc, policy, log)
                raise AssertionError("超過次數上限應該拒絕")
            except RobotError as e:
                assert "budget" in str(e)
            print("  ✅ 一小時內超過次數上限：不再自動重新定位")
        await background_search(fake)
        await mission_with_drift(fake)
        print("全部通過")
    finally:
        task.cancel()
        server.close()


async def mission_with_drift(fake):
    """simple_nav 全流程（LLM 規劃換成固定計畫）：行進中定位偏掉 → 停車 → 自動重新定位 → 重試同一步 → 到達。"""
    import robot.simple_nav as sn
    from robot.simple_nav import Plan, Step

    class FakePlanner:
        def __init__(self, **kw): pass
        async def plan(self, request, places):
            return Plan(steps=[Step(place="front_aisle")], reason="test")

    class NoLLM:
        async def aclose(self): pass

    sn.NavPlanner, sn.get_llm_client = FakePlanner, lambda name: NoLLM()
    orig = sn.Ros2Backend

    def backend(url=None):
        be = orig(url=URL)
        be.cfg["relocalization"].update(verify_watch_s=2, vgl_timeout_s=3, vgl_search_wait_s=2)
        return be
    sn.Ros2Backend = backend

    fake.vgl_offsets, fake.vgl_count, fake.vgl_respond, fake.vgl_slam_log = [(0.0, 0.0, 0.0)], 0, True, True
    fake.x, fake.y, fake.yaw, fake.speed = 1.02, -0.31, -113.0, 0.8
    fake.set_reported(1.02, -0.31, math.radians(-113.0))

    async def drift_midway():
        await asyncio.sleep(5.0)
        await fake.start_drift(46, 3.0)
    asyncio.create_task(drift_midway())
    await sn.go("前側走道", URL)
    p = fake.true_pose()
    import yaml
    fa = yaml.safe_load(open("robot/perceptor.yaml"))["places"]["front_aisle"]   # 地點會跟著地圖換，別寫死
    assert math.hypot(p[0] - fa["x"], p[1] - fa["y"]) < 0.1, (p, fa)
    fake.speed = 5.0
    print("  ✅ simple_nav：行進中定位偏掉 → 停車 → 自動重新定位 → 重試同一步 → 到達")


async def background_search(fake):
    """cuVGL 在背景找（例如別人觸發，或 cuVSLAM 定位失敗自己要提示）：不准出發、行進中停車。"""
    fake.x, fake.y, fake.yaw, fake.speed = 1.02, -0.31, -113.0, 0.8
    fake.set_reported(1.02, -0.31, math.radians(-113.0))
    fake.vgl_respond = False
    fake.trigger_vgl()                                  # 不是我們觸發的
    async with Ros2Backend(url=URL) as be:              # 像新開的程式：不知道之前發生什麼
        await be.start_cuvslam()
        await be.start_nvblox()
        try:
            await be.wait_localization_settled()
            raise AssertionError("cuVGL 在背景找時不應該出發")
        except RobotError as e:
            assert "still searching" in str(e), e
        n_goals = sum(1 for t, _ in fake.received if t == "/goal_pose")
        try:
            await be.navigate("front_aisle")
            raise AssertionError("cuVGL 在背景找時 navigate 應該拒絕")
        except RobotError as e:
            assert "still searching" in str(e), e
        assert sum(1 for t, _ in fake.received if t == "/goal_pose") == n_goals, "不應該送出目標"
        print("  ✅ 新開的程式也看得到 cuVGL 在背景找：拒絕出發，沒有送出目標")

        # 行進中 cuVGL 被觸發（例如 cuVSLAM 自己要提示）→ 停車
        fake.vgl_respond = True
        await asyncio.sleep(1.0)
        be.clear_unexpected_vgl()
        assert be.localization_health()["ok"], be.localization_health()
        fake.vgl_respond = False

        async def trigger_midway():
            await asyncio.sleep(2.0)
            fake.trigger_vgl()
        asyncio.create_task(trigger_midway())
        try:
            await be.navigate("front_aisle")
            raise AssertionError("行進中 cuVGL 開始找，應該停車")
        except RobotError as e:
            assert "still searching" in str(e), e
        assert any(l.startswith("cancel all") for l in be.log[-3:]), be.log[-3:]
        print("  ✅ 行進中 cuVGL 開始在背景找：立刻取消目標、停車")
    fake.vgl_respond = True
    await asyncio.sleep(1.0)                            # 讓背景搜尋結束


async def recover(be, svc, policy, log):
    from robot.localization import recover_localization
    return await recover_localization(be, svc, policy, log)


asyncio.run(main())

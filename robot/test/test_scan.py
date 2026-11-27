"""擺頭重新定位的測試（假 Perceptor，不用真的 LLM、不用真車）。

執行：uv run python -m robot.test.test_scan
"""
import asyncio
import math
from pathlib import Path

from robot.fake_rosbridge import serve
from robot.localization import LocalizationService, RelocalizationPolicy, recover_localization
from robot.ros2_backend import Ros2Backend
from robot.scan import FixedScan, ScanAdvice, ScanContext, VlmScan, make_scan_strategy

PORT = 9193
URL = f"ws://127.0.0.1:{PORT}"
Y0 = -113.0


def rel(fake) -> float:
    return (fake.yaw - Y0 + 180) % 360 - 180


def near(fake, deg, tol=10.0):
    return lambda f: abs((f.yaw - Y0 - deg + 180) % 360 - 180) <= tol


class ScriptedVlm(VlmScan):
    """不叫真的模型：依序回答事先寫好的建議，但照樣拍照、照樣經過 validate()。"""

    def __init__(self, cfg, answers):
        super().__init__(cfg, llm=None)
        self.answers = list(answers)
        self.calls = 0

    async def advise(self, ctx, backend):
        self.last_image = await backend.snapshot(self.image_dir / f"test_turn{ctx.turns}.jpg")
        self.calls += 1
        self.last_advice = self.answers.pop(0) if self.answers else ScanAdvice(direction="stop", angle_deg=0, reason="done")
        return self.last_advice


async def reset(fake, be):
    fake.yaw = Y0
    fake.vgl_match_if = lambda f: True
    fake.vgl_respond = True
    await asyncio.sleep(0.8)                 # 讓背景搜尋結束
    fake.set_reported(*fake.true_pose())
    fake.spins.clear()
    be.reset_drift_history()
    be.clear_unexpected_vgl()
    await asyncio.sleep(1.5)
    assert be.localization_health()["ok"], be.localization_health()


async def main():
    fake, server, task = await serve(PORT)
    fake.x, fake.y, fake.yaw = 1.02, -0.31, Y0
    fake.vgl_delay_s = 0.3
    try:
        async with Ros2Backend(url=URL) as be:
            cfg = be.cfg["relocalization"]
            cfg.update(verify_watch_s=1, vgl_timeout_s=1.5, vgl_search_wait_s=1, max_auto_per_window=99)
            sc = cfg["scan"]
            sc.update(settle_s=0.3, vgl_timeout_s=1.5, image_dir="runs/test_scan_images")
            svc = LocalizationService(be)
            await svc.start()
            policy = RelocalizationPolicy(cfg)
            log = lambda *a: None
            await asyncio.sleep(2.0)
            assert be.localization_health()["ok"], be.localization_health()

            # 0. 固定順序換成朝向：左 45 → 右 90 → 左 45 = 朝向 +45、-45（0 已經試過）
            assert FixedScan(sc).headings == [45.0, -45.0], FixedScan(sc).headings
            print("  ✅ 固定順序 [45, -90, 45] → 依序試朝向 +45°、-45°")

            # 1. 原地配對不到，左轉 45° 才看得到特徵 → 套用
            fake.vgl_match_if = near(fake, 45)
            r = await recover_localization(be, svc, policy, log, scan=FixedScan(sc))
            assert r.accepted, r
            assert fake.spins == [45.0], fake.spins
            assert abs(rel(fake) - 45) < 2, rel(fake)
            assert [g.passed for g in r.gates] == [True] * len(r.gates), r.gates
            print("  ✅ 原地配對不到 → 左轉 45° → 配對到，四道檢查都過，套用")
            await reset(fake, be)

            # 2. 左邊會撞 → 跳過，改試右邊
            fake.spin_blocked_if = lambda target: (target - Y0 + 180) % 360 - 180 > 10
            fake.vgl_match_if = near(fake, -45)
            r = await recover_localization(be, svc, policy, log, scan=FixedScan(sc))
            fake.spin_blocked_if = lambda target: False
            assert r.accepted, r
            assert fake.spins == [45.0, -45.0], fake.spins
            assert r.scan[0]["spin"].startswith("blocked") and "vgl" not in r.scan[0], r.scan[0]
            print("  ✅ 左轉會撞（Nav2 /spin 中止）→ 不在原地重試，改右轉 45° → 配對到")
            await reset(fake, be)

            # 3. 配對結果用的是轉動中（停下之前）拍的影像，停下後才送到 → 看影像時間戳丟掉，不採用
            fake.vgl_match_if = near(fake, 45)
            fake.vgl_stamp_lag_s = 5.0
            r = await recover_localization(be, svc, policy, log, scan=FixedScan(sc))
            fake.vgl_stamp_lag_s = 0.0
            assert not r.accepted, r
            assert svc.dropped_vgl, "應該有轉動中配對到、被丟掉的結果"
            print(f"  ✅ 轉動中配對到的 {len(svc.dropped_vgl)} 個結果都被丟掉（看影像時間戳），沒有採用")
            await reset(fake, be)

            # 4. 每個朝向都配對不到 → 轉回原本朝向、還原、停著；cuVGL 仍在找 → 不准開車
            fake.vgl_match_if = lambda f: False
            r = await recover_localization(be, svc, policy, log, scan=FixedScan(sc))
            assert not r.accepted and "STILL searching" in r.reason, r
            assert abs(rel(fake)) < 2, rel(fake)
            assert fake.spins == [45.0, -90.0, 45.0], fake.spins
            assert not be.localization_health()["ok"]
            print("  ✅ 都配對不到：轉回原本朝向、還原推算位置；cuVGL 還在找，健康檢查不讓車子出發")
            await reset(fake, be)

            # 5. 模型選方向：看畫面選「右 30°」→ 配對到
            fake.vgl_match_if = near(fake, -30)
            vlm = ScriptedVlm(sc, [ScanAdvice(direction="right", angle_deg=30, reason="shelves on the right")])
            r = await recover_localization(be, svc, policy, log, scan=vlm)
            assert r.accepted, r
            assert fake.spins == [-30.0], fake.spins
            assert r.scan[0]["choice"]["source"] == "vlm", r.scan[0]
            assert Path(r.scan[0]["image"]).read_bytes() == fake.image_jpeg
            print("  ✅ 模型看前鏡頭畫面選右 30° → 配對到、套用；畫面有存檔")
            await reset(fake, be)

            # 6. 模型答案不合格（角度不在清單、轉回試過的朝向）→ 改用固定順序
            fake.vgl_match_if = near(fake, 45)
            vlm = ScriptedVlm(sc, [ScanAdvice(direction="left", angle_deg=60, reason="x")])
            r = await recover_localization(be, svc, policy, log, scan=vlm)
            assert r.accepted and fake.spins == [45.0], (r, fake.spins)
            c = r.scan[0]["choice"]
            assert c["source"] == "vlm->fixed" and "not in" in c["reason"], c
            ctx = ScanContext(heading_deg=30, tried_deg=[0.0, 30.0])
            assert "already tried" in vlm.validate(ScanAdvice(direction="right", angle_deg=30, reason=""), ctx)
            assert "exceed" in vlm.validate(ScanAdvice(direction="left", angle_deg=90, reason=""),
                                            ScanContext(turned_total_deg=300))
            print("  ✅ 模型答案不合格（60° 不在清單）→ 程式擋下，改用固定順序；轉回試過的朝向、超過累計上限也會擋")
            await reset(fake, be)

            # 7. 模型喊停 → 不再擺頭，還原
            fake.vgl_match_if = lambda f: False
            vlm = ScriptedVlm(sc, [ScanAdvice(direction="stop", angle_deg=0, reason="blank walls everywhere")])
            r = await recover_localization(be, svc, policy, log, scan=vlm)
            assert not r.accepted and fake.spins == [], (r, fake.spins)
            print("  ✅ 模型判斷不值得再轉 → 不擺頭，還原並交給人")
            await reset(fake, be)

            # 8. 影子比較：照固定順序動作，同時記錄模型會怎麼選
            fake.vgl_match_if = near(fake, 45)
            shadow = ScriptedVlm(sc, [ScanAdvice(direction="right", angle_deg=45, reason="desk on the right")])
            r = await recover_localization(be, svc, policy, log, scan=FixedScan(sc), shadow=shadow)
            assert r.accepted and fake.spins == [45.0], (r, fake.spins)
            st = r.scan[0]
            assert st["choice"]["source"] == "fixed" and st["shadow_vlm"]["direction"] == "right", st
            print("  ✅ 影子模式：照固定順序轉，同時記下模型的選擇（右 45°）供比較")
            await reset(fake, be)

            # 9. spin() 的保護
            from robot.backend import RobotError
            try:
                await be.spin(120)
                raise AssertionError("單次超過 90° 應該拒絕")
            except RobotError as e:
                assert "limit" in str(e)
            s1, s2 = make_scan_strategy({"scan": dict(sc, strategy="vlm")}, llm=None, log=log)
            assert isinstance(s1, FixedScan) and s2 is None
            print("  ✅ 單次轉超過 90° 拒絕；設定 vlm 但沒有 LLM 時改用固定順序")
        print("全部通過")
    finally:
        task.cancel()
        server.close()


asyncio.run(main())

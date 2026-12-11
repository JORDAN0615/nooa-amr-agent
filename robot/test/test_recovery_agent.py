"""確定性重定位狀態機（Phase 2：RecoveryFSM + wall_match 幾何裁判）完整測試。

涵蓋所有核心路徑（零 LLM、零盲轉／盲移、實地圖幾何驗證）：
  1. cuVSLAM 停擺 → Fail-Fast（blocked_slam_down），不觸發 cuVGL、直接上鎖
  2. PRE_CHECK 假警報（guard 正常且牆面已貼合）→ resolved_no_op，零 cuVGL、零 /initialpose
  3. cuVGL 確認現有位姿（操作員回報偏了但 cuVGL 吻合原位）→ resolved_no_op，零 /initialpose
  4. 真飄移 1.7 m（超過 plausible_base_m=1.0m，模擬 12/09 #17）→ 同幀 wall_match PK 勝出 →
     自動套用 + guard verify + post-apply wall_match 驗收通過 → recovered_verified（零盲轉）
  5. cuVGL 一致但跳幅 5 m（超過 conflict_m=3.0m 上限）→ 拒絕自動套用、還原、鎖定導航防洗白、
     附雙欄對照疊圖，直到外部人工重設才解鎖
  6. cuVGL 誤配對（1.8 m 處但牆面貼合極差）→ wall_judge 拒收、還原、上鎖、附疊圖
  7. cuVGL 配對不到 → 零轉彎、零移動、不寫 /initialpose
  8. post-apply wall_match 驗收失敗 → 立刻鎖車並附 post-apply 疊圖（不洗白綠燈）
  9. 修復紀錄 runs/recovery/<日期>.jsonl 完整落盤

執行：uv run python -m robot.test.test_recovery_agent
"""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

from robot.fake_rosbridge import serve
from robot.localization import LocalizationService, Pose, RelocalizationPolicy, VglResult
from robot.recovery_agent import agentic_recover
from robot.ros2_backend import Ros2Backend
from robot.test.test_wall_match import _make_grid_from_base_pts, _sample_map_walls_in_base
from robot.wall_match import WallMatcher

PORT = 9194
URL = f"ws://127.0.0.1:{PORT}"
MAP_YAML = Path("maps/2F_cafe/occupancy_map.yaml")
OUT_DIR = Path("runs/test_recovery_overlays")
TRUE_X, TRUE_Y, TRUE_YAW = 0.05, -0.05, 2.0  # room_202 附近（牆面特徵明確）


class GridBroadcaster:
    """在背景持續推送指定車體局部點雲對應的 /nvblox_node/static_occupancy_grid（odom frame）。"""

    def __init__(self, fake, pts_base):
        self.fake = fake
        self.pts_base = pts_base
        self._task: asyncio.Task | None = None

    async def start(self):
        async def _loop():
            while True:
                ob = self.fake.odom_to_base()
                msg = _make_grid_from_base_pts(self.pts_base, ob[0], ob[1], ob[2])
                await self.fake.broadcast("/nvblox_node/static_occupancy_grid", msg)
                await asyncio.sleep(0.12)

        self._task = asyncio.create_task(_loop())
        await asyncio.sleep(0.2)

    async def stop(self):
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None


async def reset(fake, be, *, x=TRUE_X, y=TRUE_Y, yaw=TRUE_YAW):
    fake.x, fake.y, fake.yaw = x, y, yaw
    fake.vgl_match_if = lambda f: True
    fake.vgl_offsets, fake.vgl_count = [(0.0, 0.0, 0.0)], 0
    fake.vgl_slam_log = True
    await asyncio.sleep(0.8)
    fake.set_reported(x, y, math.radians(yaw))
    fake.spins.clear()
    fake.shifts.clear()
    be.reset_drift_history()
    be.clear_unexpected_vgl()
    be.clear_human_relocalize_lock()
    await asyncio.sleep(1.3)
    assert be.localization_health()["ok"], be.localization_health()


async def main():
    matcher = WallMatcher(MAP_YAML)
    true_pts = _sample_map_walls_in_base(matcher, TRUE_X, TRUE_Y, TRUE_YAW)
    wrong_pts = _sample_map_walls_in_base(matcher, TRUE_X + 2.2, TRUE_Y - 1.4, TRUE_YAW + 25.0)

    fake, server, task = await serve(PORT)
    fake.x, fake.y, fake.yaw = TRUE_X, TRUE_Y, TRUE_YAW
    fake.vgl_delay_s = 0.25
    try:
        async with Ros2Backend(url=URL) as be:
            cfg = be.cfg["relocalization"]
            cfg.update(verify_watch_s=1, vgl_timeout_s=1.2, max_auto_per_window=99)
            cfg["scan"].update(settle_s=0.2, vgl_timeout_s=1.2)
            cfg["agent"].update(image_dir="runs/test_recovery_images", time_budget_s=60, log_dir="runs/test_recovery")
            cfg["wall_match"].update(enabled=True, output_dir=str(OUT_DIR), recovery_timeout_s=1.5)
            svc = LocalizationService(be)
            await svc.start()
            policy = RelocalizationPolicy(cfg)
            log = lambda *a: None
            await asyncio.sleep(1.6)

            def initialposes():
                return sum(1 for t, _ in fake.received if t == "/initialpose")

            # 1. cuVSLAM 停擺 → 立即 Fail-Fast（blocked_slam_down），不觸發 cuVGL、直接上鎖
            await reset(fake, be)
            orig_stuck = be.cuvslam_stuck
            be.cuvslam_stuck = lambda: "cuVSLAM stuck (no frames for 35 s)"
            n_vgl0 = fake.vgl_count
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="slam stopped")
            finally:
                be.cuvslam_stuck = orig_stuck
            assert not r.accepted and r.outcome == "blocked_slam_down", r
            assert fake.vgl_count == n_vgl0 and fake.spins == [] and fake.shifts == [], (fake.vgl_count, fake.spins)
            assert not be.localization_health()["ok"], be.localization_health()
            print("  ✅ 1. cuVSLAM 停擺 → 立即 Fail-Fast（不觸發 cuVGL、不動車、上鎖）")

            # 2. PRE_CHECK 假警報（guard 正常 + wall_match aligned）→ resolved_no_op（零 cuVGL、零 /initialpose）
            await reset(fake, be)
            gb = GridBroadcaster(fake, true_pts)
            await gb.start()
            n0, nv0 = initialposes(), fake.vgl_count
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="brief settling recovered")
            finally:
                await gb.stop()
            assert r.accepted and r.outcome == "resolved_no_op", r
            assert initialposes() == n0 and fake.vgl_count == nv0, (initialposes() - n0, fake.vgl_count - nv0)
            assert r.overlay_paths and Path(r.overlay_paths[0]).exists(), r.overlay_paths
            print("  ✅ 2. PRE_CHECK 假警報 → 直接 resolved_no_op（零 cuVGL、零 /initialpose、附疊圖）")

            # 3. 操作員主動說位置不對 → 不跳過 PRE_CHECK，進 cuVGL 並確認吻合現位（不寫 /initialpose）
            await reset(fake, be)
            fake.vgl_offsets, fake.vgl_count = [(0.05, 0.0, 0.0)], 0
            fake.vgl_slam_log = False
            gb = GridBroadcaster(fake, true_pts)
            await gb.start()
            n0 = initialposes()
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="the operator says the position is wrong")
            finally:
                await gb.stop()
            fake.vgl_slam_log = True
            assert r.accepted and r.outcome == "resolved_no_op" and initialposes() == n0, (r, initialposes() - n0)
            assert "confirms the current pose" in r.reason, r.reason
            print("  ✅ 3. 操作員回報偏位但 cuVGL 吻合原位 → resolved_no_op（零 /initialpose）")

            # 4. 真飄移 1.7 m（超過 plausible_base_m=1.0m）→ 同幀 wall_match PK 勝出 →
            #    自動套用 + guard verify + post-apply wall_match 通過 → recovered_verified（零盲轉）
            await reset(fake, be)
            # 讓車體實際在 (TRUE_X, TRUE_Y, TRUE_YAW)，但地圖回報偏移了 (+1.5, -0.8, +15°)
            fake.set_reported(TRUE_X + 1.5, TRUE_Y - 0.8, math.radians(TRUE_YAW + 15.0))
            await asyncio.sleep(0.5)
            fake.vgl_offsets, fake.vgl_count = [(0.0, 0.0, 0.0)], 0  # cuVGL 正確找到真實位置 (TRUE_X, TRUE_Y, TRUE_YAW)
            gb = GridBroadcaster(fake, true_pts)
            await gb.start()
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="the operator says the position is wrong")
            finally:
                await gb.stop()
            assert r.accepted and r.outcome == "recovered_verified", r
            assert fake.spins == [] and fake.shifts == [], (fake.spins, fake.shifts)
            p = be._pose()
            assert math.hypot(p["x"] - TRUE_X, p["y"] - TRUE_Y) < 0.15, p
            assert len(r.overlay_paths) >= 2 and all(Path(op).exists() for op in r.overlay_paths), r.overlay_paths
            assert be.localization_health()["ok"], be.localization_health()
            print("  ✅ 4. 真飄移 1.7 m → wall_match PK 勝出 → 自動套用＋post-apply 驗收通過（零盲轉、附對照＋驗收圖）")

            # 5. cuVGL 一致但跳幅 5 m（超過 conflict_m=3.0m）→ 拒絕自動套用、還原、鎖住導航防洗白、外部人工重設才解鎖
            await reset(fake, be)
            fake.vgl_offsets, fake.vgl_count = [(5.0, 0.0, 0.0)], 0
            before = be._pose()
            gb = GridBroadcaster(fake, true_pts)
            await gb.start()
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="the operator says the position is wrong")
            finally:
                await gb.stop()
            assert not r.accepted and r.outcome == "needs_human_confirm", r
            assert "exceeds auto-apply safety limit" in r.reason, r.reason
            assert r.overlay_paths and Path(r.overlay_paths[0]).exists(), r.overlay_paths
            p = be._pose()
            assert math.hypot(p["x"] - before["x"], p["y"] - before["y"]) < 0.15, (p, before)
            h_locked = be.localization_health()
            assert not h_locked["ok"] and "waiting for human relocalization" in h_locked["why"], h_locked
            await svc.apply(svc.current_pose())
            await asyncio.sleep(1.2)
            assert be.localization_health()["ok"], be.localization_health()
            print("  ✅ 5. cuVGL 跳 5 m（超上限）→ 拒收還原、鎖車防洗白、附對照圖；外部人工重設後自動解鎖")

            # 6. cuVGL 誤配對（1.8 m 處但點雲不貼牆）→ wall_judge 拒收、還原、上鎖、附對照圖
            await reset(fake, be)
            fake.vgl_offsets, fake.vgl_count = [(1.8, -0.9, 18.0)], 0
            gb = GridBroadcaster(fake, true_pts)
            await gb.start()
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="the operator says the position is wrong")
            finally:
                await gb.stop()
            assert not r.accepted and r.outcome == "needs_human_confirm", r
            assert "does not fit walls strongly" in r.reason, r.reason
            assert not be.localization_health()["ok"], be.localization_health()
            assert r.overlay_paths and Path(r.overlay_paths[0]).exists(), r.overlay_paths
            print("  ✅ 6. cuVGL 誤配對（1.8 m 牆面不貼）→ wall_judge 拒收、還原、鎖車、附對照圖")

            # 7. cuVGL 配對不到 → 零轉彎、零移動、不寫 /initialpose
            await reset(fake, be)
            fake.vgl_match_if = lambda f: False
            n0 = initialposes()
            r = await agentic_recover(be, svc, policy, None, log, problem="the operator says the position is wrong")
            assert not r.accepted and r.outcome == "needs_human_confirm", r
            assert fake.spins == [] and fake.shifts == [] and initialposes() == n0, (fake.spins, initialposes() - n0)
            print("  ✅ 7. cuVGL 配對不到 → 零盲轉、零盲移、不寫 /initialpose")

            # 8. Post-apply wall_match 驗收失敗 → 即使 guard=ok 仍鎖車並附 post-apply 疊圖
            await reset(fake, be)
            fake.set_reported(TRUE_X + 1.5, TRUE_Y - 0.8, math.radians(TRUE_YAW + 15.0))
            await asyncio.sleep(0.5)
            fake.vgl_offsets, fake.vgl_count = [(0.0, 0.0, 0.0)], 0
            gb = GridBroadcaster(fake, true_pts)
            await gb.start()
            orig_apply = svc.apply

            async def apply_then_poison(pose):
                await orig_apply(pose)
                gb.pts_base = wrong_pts  # 模擬套用後環境幾何嚴重不貼

            svc.apply = apply_then_poison
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="the operator says the position is wrong")
            finally:
                svc.apply = orig_apply
                await gb.stop()
            assert not r.accepted and r.outcome == "needs_human_confirm", r
            assert "post-apply wall_match failed" in r.reason, r.reason
            assert not be.localization_health()["ok"], be.localization_health()
            assert len(r.overlay_paths) >= 2, r.overlay_paths
            print("  ✅ 8. post-apply wall_match 失敗 → 絕不洗白綠燈、立即上鎖並附驗收疊圖")

            # 9. 修復紀錄 runs/recovery/<日期>.jsonl 完整落盤
            rec = json.loads(sorted(Path("runs/test_recovery").glob("*.jsonl"))[-1].read_text().splitlines()[-1])
            kinds = {e["event"] for e in rec["events"]}
            assert {"pre_wall_match", "vgl_candidate", "wall_judge", "apply", "post_wall_match"} <= kinds, kinds
            print("  ✅ 9. 修復紀錄 runs/recovery/*.jsonl 完整紀錄每一步狀態與幾何分數")

            # 10. 2026-12-10 10:00 實車情境 A：reason=jump（wheel_only 0.1m <= 1.0m）且 pre_wall_match=aligned
            #     → 免等 cuVGL，直接以驗證過的輪速位姿重錨定 cuVSLAM ＋ verify ＋ post_wall_match → recovered_verified
            await reset(fake, be)
            fake.health = {"reason": "jump", "tilt": 0.4, "localized": "True", "wheel_only_m": "0.1"}
            await asyncio.sleep(0.6)
            h_jump = be.localization_health()
            assert h_jump["ok"] and h_jump.get("wheel_only"), h_jump
            gb = GridBroadcaster(fake, true_pts)
            await gb.start()
            nv0, ip0 = fake.vgl_count, initialposes()
            try:
                r = await agentic_recover(
                    be, svc, policy, None, log,
                    problem="SLAM rejected (reason=jump); driving on wheel odometry only: 0.1 of 3.0 m used.",
                )
            finally:
                await gb.stop()
            assert r.accepted and r.outcome == "recovered_verified", r
            assert fake.vgl_count == nv0, f"fast-heal should not invoke cuVGL, got {fake.vgl_count - nv0}"
            assert initialposes() > ip0, "fast-heal must publish /initialpose to re-anchor cuVSLAM"
            assert be.localization_health()["ok"] and not be.localization_health().get("wheel_only"), be.localization_health()
            assert len(r.overlay_paths) >= 2 and all(Path(op).exists() for op in r.overlay_paths), r.overlay_paths
            print("  ✅ 10. reason=jump 輪速 0.1m + pre_wall_match=aligned → 免 cuVGL 直接重錨定並通過驗收")

            # 11. 2026-12-10 10:00 實車情境 B：wheel_only=4.5m（超過 strict fast-heal 上限，走進 cuVGL），
            #     cuVGL 兩次抖動 0.42m 但 cuVSLAM 兩次收斂在 2.5cm 內且雙邊都貼牆 → cuvslam_converged 通過
            await reset(fake, be)
            fake.health = {"reason": "jump", "tilt": 0.4, "localized": "True", "wheel_only_m": "4.5"}
            await asyncio.sleep(0.6)
            gb = GridBroadcaster(fake, true_pts)
            await gb.start()
            orig_trigger = svc.trigger_vgl
            jitter_seq = iter([
                VglResult(
                    pose=Pose(x=TRUE_X - 0.15, y=TRUE_Y + 0.33, yaw_deg=TRUE_YAW - 2.0),
                    cuvslam_xy=(TRUE_X + 0.17, TRUE_Y + 0.06),
                    seconds=0.8,
                ),
                VglResult(
                    pose=Pose(x=TRUE_X + 0.26, y=TRUE_Y + 0.24, yaw_deg=TRUE_YAW - 4.0),
                    cuvslam_xy=(TRUE_X + 0.18, TRUE_Y + 0.08),
                    seconds=0.8,
                ),
            ])

            async def fake_jitter_vgl(*args, **kwargs):
                return next(jitter_seq)

            svc.trigger_vgl = fake_jitter_vgl
            try:
                r = await agentic_recover(
                    be, svc, policy, None, log,
                    problem="SLAM rejected (reason=jump); driving on wheel odometry only: 1.8 of 3.0 m used.",
                )
            finally:
                svc.trigger_vgl = orig_trigger
                await gb.stop()
            assert r.accepted and r.outcome == "recovered_verified", r
            assert any(g.name == "cuvslam_converged" and g.passed for g in r.gates), r.gates
            assert be.localization_health()["ok"] and not be.localization_health().get("wheel_only"), be.localization_health()
            print("  ✅ 11. cuVGL 抖動 0.42m 但 cuVSLAM 2/2 收斂 2.5cm + 牆面貼合 → 自動通過並解鎖 SLAM")

            # 12. cuVGL 真正發散（0.70m 且 cuVSLAM 未收斂）→ 拒絕且原因明確帶出雙邊牆面分數（防 LLM 誤報很差）
            await reset(fake, be)
            fake.vgl_offsets, fake.vgl_count = [(0.0, 0.0, 0.0), (0.70, 0.0, 0.0)], 0
            gb = GridBroadcaster(fake, true_pts)
            await gb.start()
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="the operator says the position is wrong")
            finally:
                await gb.stop()
            assert not r.accepted and r.outcome == "needs_human_confirm", r
            assert "Current hit20=" in r.reason and "cuVGL hit20=" in r.reason, r.reason
            print("  ✅ 12. cuVGL 發散拒絕時明確附帶雙邊 wall_match 分數（杜絕誤報牆面很差）")

            # 13. 2026-12-10 10:31 實車情境：花台／玻璃區使 pre_wall_match 誤判 misaligned，
            #     但 guard=ok 且 cuVGL + cuVSLAM 雙獨立來源精準吻合現位（<=0.25m/6°）→ 確認現位不誤鎖
            await reset(fake, be)
            fake.vgl_offsets, fake.vgl_count = [(0.02, -0.01, 0.0)], 0
            fake.vgl_slam_log = True
            gb = GridBroadcaster(fake, wrong_pts)  # 模擬花台灌木叢／玻璃點雲導致 pre_check=misaligned
            await gb.start()
            n0 = initialposes()
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="the operator says the position is wrong")
            finally:
                await gb.stop()
            assert r.accepted and r.outcome == "resolved_no_op", r
            assert initialposes() == n0, f"confirm-current must not publish /initialpose, got {initialposes() - n0}"
            assert be.localization_health()["ok"], be.localization_health()
            print("  ✅ 13. 花台／玻璃區 pre_wall_match=misaligned 但 cuVGL+cuVSLAM 2cm 吻合現位 → 確認放行不誤鎖")

            # 14. 2026-12-10 10:55 實車情境：tables 桌椅區 guard=settling 且 2D wall_match 低分（~30%），
            #     但 cuVGL + cuVSLAM 2/2 收斂且輪速 plausible（0.05m）→ 主線直接放行並解鎖，不受桌椅低分卡關
            await reset(fake, be)
            fake.health = {"reason": "settling", "tilt": 0.4, "localized": "True"}
            await asyncio.sleep(0.5)
            gb = GridBroadcaster(fake, wrong_pts)  # 模擬桌椅區 2D wall_match 分數極低（~30%）
            await gb.start()
            orig_trigger = svc.trigger_vgl
            t14_seq = iter([
                VglResult(
                    pose=Pose(x=TRUE_X + 0.02, y=TRUE_Y - 0.29, yaw_deg=TRUE_YAW + 6.0),
                    cuvslam_xy=(TRUE_X + 0.05, TRUE_Y - 0.25),
                    seconds=0.8,
                ),
                VglResult(
                    pose=Pose(x=TRUE_X - 0.04, y=TRUE_Y + 0.03, yaw_deg=TRUE_YAW + 6.0),
                    cuvslam_xy=(TRUE_X - 0.01, TRUE_Y - 0.06),
                    seconds=0.8,
                ),
            ])

            async def fake_t14_vgl(*args, **kwargs):
                return next(t14_seq)

            svc.trigger_vgl = fake_t14_vgl
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="reason=settling for 8.5 s (> 8.0 s)")
            finally:
                svc.trigger_vgl = orig_trigger
                await gb.stop()
            assert r.accepted and r.outcome == "recovered_verified", r
            assert any(g.name == "primary_consensus" and g.passed for g in r.gates), r.gates
            assert be.localization_health()["ok"], be.localization_health()
            print("  ✅ 14. tables 桌椅區 2D wall_match 低分但 cuVGL+cuVSLAM+輪速一致 → 主線直接放行不誤鎖")

            # 15. 2026-12-11 10:37 實車情境：reason=tilt、wheel_only=3.2m（預算剛滿）但牆面高信心貼合
            #     (hit20>=50%, mean<=0.25m, drift<=0.25m/8°, >=500 pts) → Tier 2 strict wall fast-heal 直接救回、不打 cuVGL
            await reset(fake, be)
            fake.health = {"reason": "tilt", "tilt": 14.2, "localized": "True", "wheel_only_m": "3.2"}
            await asyncio.sleep(0.6)
            gb = GridBroadcaster(fake, true_pts)
            await gb.start()
            nv0, ip0 = fake.vgl_count, initialposes()
            try:
                r = await agentic_recover(
                    be, svc, policy, None, log,
                    problem="reason=tilt, tilt=14.2°, wheel-odometry-only budget used up (3.2 m > 3.0 m)",
                )
            finally:
                await gb.stop()
            assert r.accepted and r.outcome == "recovered_verified", r
            assert fake.vgl_count == nv0, f"strict wall fast-heal must skip cuVGL, got {fake.vgl_count - nv0}"
            assert initialposes() > ip0
            assert any(g.name == "pre_wall_fast_heal" and g.passed for g in r.gates), r.gates
            print("  ✅ 15. reason=tilt 輪速 3.2m + 牆面高信心貼合 → strict wall fast-heal 直接重錨定、免打 cuVGL")

            # 16. 嚴格門檻防呆：wheel_only=3.2m 若牆面吻合度低（~35%，僅能過寬鬆桌椅規則）→ 不可 fast-heal，照常交給 cuVGL
            await reset(fake, be)
            fake.health = {"reason": "tilt", "tilt": 14.2, "localized": "True", "wheel_only_m": "3.2"}
            await asyncio.sleep(0.6)
            fake.vgl_offsets, fake.vgl_count = [(0.0, 0.0, 0.0)], 0
            # 混入 65% 偏移 0.65m 的雜點使 hit20 掉到 ~35%（低於 strict 50% 門檻）
            noisy_pts = [p if i % 3 == 0 else (p[0] + 0.65, p[1] + 0.65) for i, p in enumerate(true_pts)]
            gb = GridBroadcaster(fake, noisy_pts)
            await gb.start()
            nv0 = fake.vgl_count
            try:
                r = await agentic_recover(
                    be, svc, policy, None, log,
                    problem="reason=tilt, tilt=14.2°, wheel-odometry-only budget used up (3.2 m > 3.0 m)",
                )
            finally:
                await gb.stop()
            assert fake.vgl_count > nv0, "low-confidence wall_match at 3.2m must NOT fast-heal and must fall through to cuVGL"
            assert not any(g.name == "pre_wall_fast_heal" for g in r.gates), r.gates
            print("  ✅ 16. wheel_only=3.2m 但牆面分數低（~35%）→ 嚴格門檻擋下 fast-heal，改走 cuVGL 防假對準")

            # 17. 2026-12-11 11:31 實車情境：閉環修正觸發 drift（guard=ok），cuVGL #1 抖 0.45m/8.6°
            #     但兩次 cuVSLAM 收斂在 3mm 且最新 cuVGL 與現位只差 2cm/0.2°（即使舊錨點差 23°）→ 確認現位放行
            await reset(fake, be)
            gb = GridBroadcaster(fake, wrong_pts)  # 模擬玻璃走道使 pre_check=misaligned
            await gb.start()
            orig_trigger = svc.trigger_vgl
            orig_dead = be.dead_reckoned_pose
            be.dead_reckoned_pose = lambda: {
                "pose": {"x": TRUE_X + 0.26, "y": TRUE_Y - 0.18, "yaw_deg": TRUE_YAW - 23.0},
                "wheel_dist_m": 0.9, "anchor_age_s": 5.0,
            }
            t17_seq = iter([
                VglResult(
                    pose=Pose(x=TRUE_X + 0.32, y=TRUE_Y + 0.32, yaw_deg=TRUE_YAW + 8.8),
                    cuvslam_xy=(TRUE_X - 0.02, TRUE_Y - 0.01),
                    seconds=3.2,
                ),
                VglResult(
                    pose=Pose(x=TRUE_X - 0.01, y=TRUE_Y + 0.01, yaw_deg=TRUE_YAW + 0.2),
                    cuvslam_xy=(TRUE_X - 0.018, TRUE_Y - 0.008),
                    seconds=3.1,
                ),
            ])

            async def fake_t17_vgl(*args, **kwargs):
                return next(t17_seq)

            svc.trigger_vgl = fake_t17_vgl
            n0 = initialposes()
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="map->odom moved 0.26 m / 22° in 5 s")
            finally:
                svc.trigger_vgl = orig_trigger
                be.dead_reckoned_pose = orig_dead
                await gb.stop()
            assert r.accepted and r.outcome == "resolved_no_op", r
            assert initialposes() == n0
            assert any(g.name == "cuvslam_converged" and g.passed for g in r.gates), r.gates
            print("  ✅ 17. 11:31 實車情境：cuVGL #1 角度抖 8.6° 但 cuVSLAM 2/2 收斂 3mm 且吻合現位 → 放行不誤鎖")

            # 18. 2026-12-11 11:39 實車情境：玻璃走道閉環修正 17° 觸發 drift（guard=ok），
            #     cuVGL 2/2 差 3cm/0.9°、cuVSLAM 2/2 吻合現位 2cm，僅舊錨點差 24° 致 plausible 未過 → 確認現位放行
            await reset(fake, be)
            gb = GridBroadcaster(fake, wrong_pts)  # 模擬玻璃走道 hit20~30%
            await gb.start()
            orig_trigger = svc.trigger_vgl
            orig_dead = be.dead_reckoned_pose
            be.dead_reckoned_pose = lambda: {
                "pose": {"x": TRUE_X + 0.60, "y": TRUE_Y - 0.05, "yaw_deg": TRUE_YAW - 17.5},
                "wheel_dist_m": 0.9, "anchor_age_s": 5.0,
            }
            t18_seq = iter([
                VglResult(
                    pose=Pose(x=TRUE_X + 0.08, y=TRUE_Y + 0.27, yaw_deg=TRUE_YAW + 7.5),
                    cuvslam_xy=(TRUE_X - 0.01, TRUE_Y + 0.02),
                    seconds=6.9,
                ),
                VglResult(
                    pose=Pose(x=TRUE_X + 0.06, y=TRUE_Y + 0.24, yaw_deg=TRUE_YAW + 6.5),
                    cuvslam_xy=(TRUE_X - 0.01, TRUE_Y + 0.03),
                    seconds=3.6,
                ),
            ])

            async def fake_t18_vgl(*args, **kwargs):
                return next(t18_seq)

            svc.trigger_vgl = fake_t18_vgl
            n0 = initialposes()
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="map->odom moved 0.61 m / 17° in 5 s")
            finally:
                svc.trigger_vgl = orig_trigger
                be.dead_reckoned_pose = orig_dead
                await gb.stop()
            assert r.accepted and r.outcome == "resolved_no_op", r
            assert initialposes() == n0
            assert any(g.name == "confirm_current_consensus" and g.passed for g in r.gates), r.gates
            print("  ✅ 18. 11:39 實車情境：玻璃走道閉環修正使舊錨點差 24°，但 cuVGL+cuVSLAM 2/2 確認現位 → 放行不誤鎖")

            # 19. 2026-12-11 12:00 實車情境：settling 觸發重定位，cuVGL #1 抖 0.52m，
            #     但 cuVSLAM 2/2 收斂 5mm、最新 cuVGL #2 離 cuVSLAM 僅 0.21m、plausible 通過 → 收斂放行
            await reset(fake, be)
            fake.health = {"reason": "settling", "tilt": 0.4, "localized": "True"}
            await asyncio.sleep(0.5)
            gb = GridBroadcaster(fake, wrong_pts)
            await gb.start()
            orig_trigger = svc.trigger_vgl
            t19_seq = iter([
                VglResult(
                    pose=Pose(x=TRUE_X + 0.36, y=TRUE_Y + 0.58, yaw_deg=TRUE_YAW + 2.0),
                    cuvslam_xy=(TRUE_X + 0.21, TRUE_Y + 0.09),
                    seconds=5.8,
                ),
                VglResult(
                    pose=Pose(x=TRUE_X + 0.28, y=TRUE_Y + 0.28, yaw_deg=TRUE_YAW + 0.0),
                    cuvslam_xy=(TRUE_X + 0.21, TRUE_Y + 0.085),
                    seconds=18.0,
                ),
            ])

            async def fake_t19_vgl(*args, **kwargs):
                return next(t19_seq)

            svc.trigger_vgl = fake_t19_vgl
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="reason=settling for 8.2 s (> 8.0 s)")
            finally:
                svc.trigger_vgl = orig_trigger
                await gb.stop()
            assert r.accepted and r.outcome == "recovered_verified", r
            assert any(g.name == "cuvslam_converged" and g.passed for g in r.gates), r.gates
            print("  ✅ 19. 12:00 實車情境：cuVGL #1 抖 0.52m 但 cuVSLAM 收斂 5mm + 最新 cuVGL 吻合 → 自動套用不誤鎖")

            # 20. 2026-12-11 13:05 實車情境：玻璃走道真飄 0.72m/22°，cuVGL+cuVSLAM+plausible 四閘門全過
            #     → 直接走主線套用並驗證，不被 before 角度差 22° (>20°) 退回玻璃牆 wall_match 誤殺
            await reset(fake, be)
            fake.set_reported(TRUE_X - 0.66, TRUE_Y + 0.30, math.radians(TRUE_YAW + 22.0))
            await asyncio.sleep(0.5)
            gb = GridBroadcaster(fake, wrong_pts)
            await gb.start()
            orig_trigger = svc.trigger_vgl
            orig_dead = be.dead_reckoned_pose
            be.dead_reckoned_pose = lambda: {
                "pose": {"x": TRUE_X + 0.55, "y": TRUE_Y - 0.12, "yaw_deg": TRUE_YAW - 10.0},
                "wheel_dist_m": 2.1, "anchor_age_s": 5.0,
            }
            t20_seq = iter([
                VglResult(
                    pose=Pose(x=TRUE_X + 0.06, y=TRUE_Y - 0.01, yaw_deg=TRUE_YAW),
                    cuvslam_xy=(TRUE_X + 0.09, TRUE_Y),
                    seconds=4.6,
                ),
                VglResult(
                    pose=Pose(x=TRUE_X, y=TRUE_Y, yaw_deg=TRUE_YAW),
                    cuvslam_xy=(TRUE_X + 0.09, TRUE_Y - 0.005),
                    seconds=2.9,
                ),
            ])

            async def fake_t20_vgl(*args, **kwargs):
                return next(t20_seq)

            svc.trigger_vgl = fake_t20_vgl
            try:
                r = await agentic_recover(be, svc, policy, None, log, problem="map->odom moved 1.24 m / 32° in 5 s")
            finally:
                svc.trigger_vgl = orig_trigger
                be.dead_reckoned_pose = orig_dead
                await gb.stop()
            assert r.accepted and r.outcome == "recovered_verified", r
            assert any(g.name == "primary_consensus" and g.passed for g in r.gates), r.gates
            print("  ✅ 20. 13:05 實車情境：真飄 0.72m/22° 但四主閘門全過 → 走主線自動拉回，不被 20° 門檻誤殺")

        print("全部通過")
    finally:
        task.cancel()
        server.close()
        await server.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())

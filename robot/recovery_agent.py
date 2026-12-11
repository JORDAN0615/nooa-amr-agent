"""確定性重定位狀態機：以 cuVGL + cuVSLAM + 輪速合理性為主力，異常時才由 wall_match 介入裁判／產圖。

狀態流轉（全程靜止，絕不盲轉／盲移）：
  1. PRE_CHECK
     - cuVSLAM 停擺 → 立即 Fail-Fast（blocked_slam_down），不浪費重試。
     - 唯讀 wall_match 僅作正向加速捷徑：guard 正常且 aligned → 假警報（resolved_no_op）；
       jump/tilt 且純輪速 <= 1.0 m 且 aligned → 直接重錨定並驗收。非 aligned 時不擋路，交回主線。
  2. VGL_CANDIDATE
     - 保持靜止，單次執行 cuVGL（_vgl_pair）；配不到直接上鎖並附現況疊圖轉交人工。
  3. GEOMETRIC_JUDGE
     - 主線（cuVGL + cuVSLAM + 輪速 plausible 全過且 <= 3 m 上限）：
       直接信任並套用（或確認現位），不受桌椅／花台／玻璃區 2D 牆面低分干擾；套用後由 guard verify 驗收。
     - 異常升級線（core 未過、超出 3 m 上限、或超出輪速 plausible 範圍如 1.7 m 真飄移 / 1.8 m 誤配對）：
       呼叫 wall_match 同幀雙候選 PK（compare_poses）並附對照疊圖；只有高貼牆且顯著領先才放行並做 post-apply 驗收，
       否則還原、上鎖並附圖交人工。
  4. APPLY_AND_VERIFY
     - 寫入 /initialpose、等 guard 穩定（svc.verify）；若為越權覆寫輪速的大跳幅（wall_match 升級線），
       再抽一幀實時 nvblox 做 post-apply wall_match 二次驗收。
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from robot.backend import RobotError
from robot.localization import Gate, Pose, RelocResult, _dead, _vgl_pair
from robot.paths import project_path


RecoveryOutcome = Literal[
    "resolved_no_op",
    "recovered_verified",
    "needs_human_confirm",
    "blocked_slam_down",
]


class StepRecord(BaseModel):
    step: int
    skill: str
    args: dict = {}
    reason: str
    outcome: str


class RecoveryAction(BaseModel):
    """保留匯入相容層（Phase 2 確定性 FSM 不再由 LLM 回傳 RecoveryAction）。"""
    skill: str = "ask_human"
    reason: str = ""
    angle_deg: float | None = None
    distance_m: float | None = None


class LlmDecider:
    """保留匯入相容層；Phase 2 確定性 FSM 不再於恢復迴圈呼叫 LLM。"""

    def __init__(self, llm=None):
        self.llm = llm


class RecoveryFSM:
    """一次確定性重定位流程的狀態與紀錄。全程靜止（不呼叫 spin/shift）。"""

    def __init__(self, backend, svc, policy, log=print):
        self.be, self.svc, self.policy, self.log = backend, svc, policy, log
        self.cfg = policy.cfg
        self.acfg = policy.cfg.get("agent") or {}
        self.wcfg = policy.cfg.get("wall_match") or {}
        self.cands: dict[str, Pose] = {}
        self.gates: list[Gate] = []
        self.steps: list[StepRecord] = []
        self.overlays: list[str] = []
        self.still: float | None = None
        self.applied: Pose | None = None
        self.conflict: dict | None = None
        self._did_undo = False
        self._undo_min_est = 0
        self.journal: list[dict] = []

    def _note(self, **kw) -> None:
        self.journal.append({"t": time.strftime("%H:%M:%S"), **kw})

    def _step(self, skill: str, reason: str, outcome: str, args: dict | None = None) -> None:
        idx = len(self.steps)
        rec = StepRecord(step=idx, skill=skill, args=args or {}, reason=reason, outcome=outcome)
        self.steps.append(rec)
        self.log(f"[recovery] Step {idx} {skill} → {outcome}")

    def _overlay_path(self, tag: str) -> Path:
        out_dir = project_path(self.wcfg.get("output_dir", "runs/wall_checks"))
        ts = time.strftime("%Y%m%d_%H%M%S")
        return out_dir / f"rec_{ts}_{tag}.png"

    def _add_overlay(self, path: str | None) -> None:
        if path and path not in self.overlays:
            self.overlays.append(path)

    async def _apply(self, pose: Pose, why: str) -> None:
        self.log(f"[recovery] 寫入位置 {pose}：{why}")
        self._note(event="apply", pose=pose.model_dump() if hasattr(pose, "model_dump") else vars(pose), why=why)
        await self.svc.apply(pose)

    async def _undo_if_moved(self, before: Pose | None) -> str:
        now = self.svc.current_pose()
        if not (before and now and (now.dist(before) > 0.10 or now.dyaw(before) > 3.0)):
            return ""
        try:
            est_before = self.be.guard_pose_estimates() if hasattr(self.be, "guard_pose_estimates") else 0
            await self._apply(before, f"undo: map pose moved {now.dist(before):.2f} m during rejected recovery")
            self._did_undo = True
            if hasattr(self.be, "guard_pose_estimates"):
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline and self.be.guard_pose_estimates() <= est_before:
                    await asyncio.sleep(0.1)
                self._undo_min_est = max(self._undo_min_est, self.be.guard_pose_estimates(), est_before + 1)
            return ""
        except RobotError as e:
            return f"; could not undo pose change: {e}"

    async def _capture_wall_pts(self):
        """嘗試唯讀抽取 1 幀 nvblox 點雲；不可用時回傳 None（不中斷恢復流程）。"""
        if not self.wcfg.get("enabled", True) or not hasattr(self.be, "capture_nvblox_points"):
            return None
        timeout_s = float(self.wcfg.get("recovery_timeout_s", 2.0))
        try:
            matcher, pts_base, wcfg = await self.be.capture_nvblox_points(timeout_s=timeout_s)
            min_pts = int(wcfg.get("min_points", 150))
            if pts_base.shape[0] < min_pts:
                self._note(event="wall_capture", ok=False, n_pts=int(pts_base.shape[0]), reason="too_few_points")
                return None
            self._note(event="wall_capture", ok=True, n_pts=int(pts_base.shape[0]))
            return matcher, pts_base, wcfg
        except Exception as e:
            self._note(event="wall_capture", ok=False, reason=repr(e))
            return None

    def _finish(
        self,
        accepted: bool,
        outcome: RecoveryOutcome,
        reason: str,
        *,
        force_lock: bool = False,
        lock_reason: str = "",
    ) -> RelocResult:
        if accepted:
            if hasattr(self.be, "clear_human_relocalize_lock"):
                self.be.clear_human_relocalize_lock()
        elif force_lock or self.conflict or self._did_undo:
            if hasattr(self.be, "lock_needs_human_relocalize"):
                why_lock = lock_reason or (
                    f"cuVGL conflict ({self.conflict['dist_m']} m from reference)"
                    if self.conflict else "recovery did not pass wall verification"
                )
                self.be.lock_needs_human_relocalize(
                    why_lock, min_pose_estimates=self._undo_min_est if self._did_undo else None
                )

        if not accepted and self.conflict:
            c = self.conflict
            reason = (
                f"cuVGL consistently says {c['vgl']}, {c['dist_m']} m from {c['ref_label']} "
                f"{c['ref']}: exceeds auto-apply safety limit; compare the overlay and apply manually. ({reason})"
            )
        if not accepted and hasattr(self.be, "vgl_searching") and self.be.vgl_searching():
            reason += (
                "; cuVGL is STILL searching in the background and cannot be stopped: keep the robot "
                "still (driving is refused until it finishes), or restart Perceptor"
            )

        self.final = {
            "accepted": accepted,
            "outcome": outcome,
            "reason": reason,
            "candidates": {k: str(v) for k, v in self.cands.items()},
            "overlays": list(self.overlays),
            "steps": [s.model_dump() for s in self.steps],
        }
        return RelocResult(
            accepted=accepted,
            applied=self.applied if accepted else self.cands.get("dead_reckoned"),
            candidates=self.cands,
            gates=self.gates,
            reason=reason,
            scan=[s.model_dump() for s in self.steps],
            outcome=outcome,
            overlay_paths=list(self.overlays),
        )

    def write_log(self, problem: str) -> None:
        try:
            d = project_path(self.acfg.get("log_dir", "runs/recovery"))
            d.mkdir(parents=True, exist_ok=True)
            rec = {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "problem": problem,
                **getattr(self, "final", {"accepted": False, "outcome": "error", "reason": "ended without a result"}),
                "events": self.journal,
            }
            with open(d / f"{time.strftime('%Y%m%d')}.jsonl", "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except Exception as e:
            self.log(f"[recovery] 寫修復紀錄失敗：{e!r}")

    def _cuvslam_converged_ok(self, vgls, gmap: dict[str, Gate]) -> Gate | None:
        """當 wall_match 可用時，允許 cuVGL 單次小抖動（<=0.55m/8°）只要 cuVSLAM 兩次收斂在同一處（<=0.25m）。"""
        if not (gmap.get("still") and gmap["still"].passed):
            return None
        got = [v for v in vgls if v.pose]
        if len(got) < 2 or any(v.cuvslam_xy is None for v in got):
            return None
        max_vgl_m = max(a.pose.dist(b.pose) for i, a in enumerate(got) for b in got[i + 1:])
        max_vgl_deg = max(a.pose.dyaw(b.pose) for i, a in enumerate(got) for b in got[i + 1:])
        max_slam_m = max(
            math.hypot(a.cuvslam_xy[0] - b.cuvslam_xy[0], a.cuvslam_xy[1] - b.cuvslam_xy[1])
            for i, a in enumerate(got) for b in got[i + 1:]
        )
        max_vs_slam = max(
            math.hypot(v.pose.x - v.cuvslam_xy[0], v.pose.y - v.cuvslam_xy[1])
            for v in got
        )
        tol_vgl_m = float(self.acfg.get("fsm_repeat_tol_m", 0.55))
        tol_vgl_deg = float(self.acfg.get("fsm_repeat_tol_deg", 12.0))
        tol_slam_m = float(self.acfg.get("fsm_slam_converge_m", 0.25))
        tol_vs_slam = float(self.acfg.get("fsm_vgl_vs_slam_m", 0.65))
        tol_latest_vs_slam = float(self.acfg.get("fsm_latest_vgl_vs_slam_m", 0.30))
        latest = got[-1]
        latest_vs_slam = math.hypot(latest.pose.x - latest.cuvslam_xy[0], latest.pose.y - latest.cuvslam_xy[1])
        ok = (
            max_vgl_m <= tol_vgl_m
            and max_vgl_deg <= tol_vgl_deg
            and max_slam_m <= tol_slam_m
            and max_vs_slam <= tol_vs_slam
            and (latest_vs_slam <= tol_latest_vs_slam or max_vs_slam <= 0.50)
        )
        if not ok:
            return None
        return Gate(
            name="cuvslam_converged",
            passed=True,
            detail=(
                f"cuVSLAM converged {len(got)}/{len(got)} within {max_slam_m:.2f} m "
                f"(cuVGL spread {max_vgl_m:.2f} m / {max_vgl_deg:.1f}°, max vs SLAM {max_vs_slam:.2f} m)"
            ),
        )

    async def _apply_and_verify(
        self,
        target_pose: Pose,
        why_apply: str,
        *,
        run_post_wall: bool,
        success_label: str,
    ) -> RelocResult:
        """State 4：寫入 /initialpose、等 guard 穩定，並視情況做實時 post-apply wall_match 驗收。"""
        await self._apply(target_pose, why_apply)
        ok, why = await self.svc.verify(target_pose)
        self.gates.append(Gate(name="verify_after_apply", passed=ok, detail=why))
        self._note(event="verify_after_apply", passed=ok, detail=why)

        if ok and run_post_wall:
            post_bundle = await self._capture_wall_pts()
            cur_after = self.svc.current_pose()
            if post_bundle is not None and cur_after is not None:
                p_matcher, p_pts, p_wcfg = post_bundle
                post_chk = await asyncio.to_thread(
                    p_matcher.check_alignment,
                    cur_after.x, cur_after.y, cur_after.yaw_deg, p_pts,
                    p_wcfg, self._overlay_path("post"),
                )
                self._add_overlay(post_chk.overlay_path)
                post_ok = post_chk.verdict != "misaligned"
                self.gates.append(Gate(name="post_wall_match", passed=post_ok, detail=post_chk.summary))
                self._note(
                    event="post_wall_match",
                    verdict=post_chk.verdict,
                    hit20=post_chk.reported.hit_20cm,
                    mean_dist=post_chk.reported.mean_dist_m,
                    overlay=post_chk.overlay_path,
                )
                if not post_ok:
                    ok = False
                    why = f"post-apply wall_match failed: {post_chk.summary}"

        self._step("apply_and_verify", "apply /initialpose + guard & post wall verify", f"{'OK' if ok else 'FAIL'}: {why}")
        if ok:
            self.applied = target_pose
            return self._finish(True, "recovered_verified", f"{success_label} {target_pose}")

        return self._finish(
            False, "needs_human_confirm",
            f"applied pose {target_pose} failed post-apply verification: {why}",
            force_lock=True, lock_reason=why,
        )

    async def run(self, problem: str) -> RelocResult:
        # ── 準備：停車、靜止 ──
        if self.svc.goal_active():
            await self.be.cancel()
        settle_s = float((self.cfg.get("scan") or {}).get("settle_s", 0.5))
        self.still = await self.svc.wait_still(settle_s=settle_s)

        # ── State 1: PRE_CHECK ──
        stuck = self.be.cuvslam_stuck()
        if stuck:
            self._note(event="pre_check", slam_stuck=stuck)
            self._step("pre_check", "verify cuVSLAM liveness", f"blocked: {stuck}")
            return self._finish(
                False, "blocked_slam_down",
                f"{stuck}; handing over to a person",
                force_lock=True, lock_reason=stuck,
            )

        before = self.svc.current_pose()
        dead_pose, _ = _dead(self.be, self.cands, self.log)
        health = self.be.localization_health()
        guard_ok = health.get("reason") in ("ok", "localized", "settled")
        wheel_only = health.get("wheel_only") if isinstance(health.get("wheel_only"), dict) else None
        p_low = (problem or "").lower()
        operator_claims_wrong = ("position is wrong" in p_low) or ("operator" in p_low and "wrong" in p_low)

        wall_bundle = await self._capture_wall_pts()
        pre_chk = None
        if wall_bundle is not None and before is not None:
            matcher, pts_base, wcfg = wall_bundle
            pre_chk = await asyncio.to_thread(
                matcher.check_alignment,
                before.x, before.y, before.yaw_deg, pts_base,
                wcfg, self._overlay_path("pre"),
            )
            self._note(event="pre_wall_match", verdict=pre_chk.verdict,
                       hit20=pre_chk.reported.hit_20cm, mean_dist=pre_chk.reported.mean_dist_m,
                       drift_m=pre_chk.drift_m, drift_deg=pre_chk.drift_deg)
            self._step("pre_check", "read-only wall alignment check", pre_chk.summary)
            if not operator_claims_wrong and guard_ok and pre_chk.verdict == "aligned":
                self._add_overlay(pre_chk.overlay_path)
                self.be.reset_drift_history()
                self.applied = before
                self.gates.append(Gate(name="pre_wall_match", passed=True, detail=pre_chk.summary))
                return self._finish(
                    True, "resolved_no_op",
                    f"pre-check confirms current pose {before} aligns with walls ({pre_chk.verdict}); nothing changed",
                )
            # jump / tilt 保護中但牆面明確貼合：
            #   Tier 1: wheel_only <= fast_heal_max_wheel_m (1.0 m) 且 pre_wall_match == aligned
            #   Tier 2: wheel_only <= fast_heal_strict_max_wheel_m (4.0 m) 且符合嚴格高信心門檻
            #           (hit20 >= 50%, mean_dist <= 0.25 m, drift <= 0.25 m / 8°, n_pts >= 500)
            # 直接把驗證過的輪速位姿寫回 /initialpose 拉回 cuVSLAM，再做完整 verify + post-apply 驗收，
            # 避免在窗邊弱特徵區硬打 cuVGL 導致 cuVSLAM 卡死在 LocalizeInMap。
            fast_heal_max_m = float(self.acfg.get("fast_heal_max_wheel_m", 1.0))
            strict_max_m = float(self.acfg.get("fast_heal_strict_max_wheel_m", 4.0))
            strict_min_hit20 = float(self.acfg.get("fast_heal_strict_min_hit20", 0.50))
            strict_max_mean = float(self.acfg.get("fast_heal_strict_max_mean_m", 0.25))
            strict_max_drift_m = float(self.acfg.get("fast_heal_strict_max_drift_m", 0.25))
            strict_max_drift_deg = float(self.acfg.get("fast_heal_strict_max_drift_deg", 8.0))
            strict_min_pts = int(self.acfg.get("fast_heal_strict_min_pts", 250))
            reason_raw = str(health.get("reason") or "")
            slam_reject = (health.get("localized") == "True" and reason_raw in ("jump", "tilt"))
            w_m: float | None = None
            if wheel_only is not None and "m" in wheel_only:
                w_m = float(wheel_only["m"])
            elif slam_reject and health.get("wheel_only_m") is not None:
                try:
                    w_m = float(health["wheel_only_m"])
                except (TypeError, ValueError):
                    w_m = None
            fast_tier1 = (wheel_only is not None and w_m is not None and w_m <= fast_heal_max_m and pre_chk.verdict == "aligned")
            fast_tier2 = (
                slam_reject
                and w_m is not None
                and w_m <= strict_max_m
                and pre_chk.verdict == "aligned"
                and pre_chk.reported.n_pts >= strict_min_pts
                and pre_chk.reported.hit_20cm >= strict_min_hit20
                and pre_chk.reported.mean_dist_m <= strict_max_mean
                and pre_chk.drift_m <= strict_max_drift_m
                and pre_chk.drift_deg <= strict_max_drift_deg
            )
            if not operator_claims_wrong and not guard_ok and (fast_tier1 or fast_tier2):
                self._add_overlay(pre_chk.overlay_path)
                tier_tag = "fast-heal" if fast_tier1 else "strict wall fast-heal"
                detail = (
                    f"guard in {reason_raw or (wheel_only or {}).get('reason')} with {w_m:.2f} m wheel travel "
                    f"and pre_wall_match={pre_chk.verdict} (hit20={pre_chk.reported.hit_20cm*100:.1f}%, "
                    f"mean={pre_chk.reported.mean_dist_m:.2f}m, drift={pre_chk.drift_m:.2f}m/{pre_chk.drift_deg:.1f}°, "
                    f"{pre_chk.reported.n_pts} pts); re-anchoring cuVSLAM to verified pose ({tier_tag})"
                )
                self.gates.append(Gate(name="pre_wall_fast_heal", passed=True, detail=detail))
                self._note(event="pre_wall_fast_heal", tier=tier_tag, wheel_only_m=w_m, reason=reason_raw, pose=str(before))
                return await self._apply_and_verify(
                    before,
                    f"pre-check {tier_tag}: {detail}",
                    run_post_wall=True,
                    success_label="re-anchored cuVSLAM to wall-verified pose",
                )
        else:
            self._step("pre_check", "cuVSLAM alive; wall_match unavailable or skipped", "proceeding to cuVGL")

        # ── State 2: VGL_CANDIDATE (靜止單次觸發 cuVGL，不盲轉不盲移) ──
        vgls = await _vgl_pair(self.svc, self.policy, self.log, self.cands, self.still, "t1_")
        dead_pose, wheel_dist = _dead(self.be, self.cands, self.log)
        gates = self.policy.evaluate(vgls, dead_pose, wheel_dist)
        moving = self.svc.moving()
        gates[0] = Gate(
            name="still",
            passed=not moving,
            detail="robot moved during cuVGL" if moving else "robot stayed still during cuVGL",
        )
        self.gates = gates
        got = [v.pose for v in vgls if v.pose]
        for g in gates:
            self.log(f"[recovery]   {'✅' if g.passed else '❌'} {g.name}: {g.detail}")
        self._note(
            event="vgl_candidate",
            vgl=[None if not v.pose else str(v.pose) for v in vgls],
            cuvslam=[v.cuvslam_xy for v in vgls],
            dead_reckoned=str(dead_pose),
            wheel_dist_m=round(wheel_dist, 2),
            gates=[{"name": g.name, "passed": g.passed, "detail": g.detail} for g in gates],
        )

        if not got:
            undo_err = await self._undo_if_moved(before)
            if pre_chk is not None:
                self._add_overlay(pre_chk.overlay_path)
            failed = "; ".join(f"{g.name} ({g.detail})" for g in gates if not g.passed)
            msg = f"no cuVGL match (robot stayed stationary): {failed}{undo_err}"
            self._step("vgl_candidate", "stationary cuVGL", msg)
            return self._finish(False, "needs_human_confirm", msg)

        vgl_pose = got[-1]
        gmap = {g.name: g for g in gates}
        self._step("vgl_candidate", "stationary cuVGL", f"matched {vgl_pose}")

        # ── State 3: GEOMETRIC_JUDGE ──
        # 3a. 確認現位捷徑：guard 正常、車子靜止、cuVGL 兩次一致且吻合嘗試前地圖位置。
        #     若 pre_check 判 misaligned（例如花台灌木叢／玻璃房拉低 2D 牆面分數），
        #     仍須同時有 cuVSLAM 確認（vgl_vs_cuvslam 通過）才放行，避免雙獨立來源 2 cm 吻合反被誤鎖。
        ctol_m = float(self.acfg.get("confirm_tol_m", 0.25))
        ctol_deg = float(self.acfg.get("confirm_tol_deg", 6.0))
        still_ok = bool(gmap.get("still") and gmap["still"].passed)
        vgl_cons_ok = bool(gmap.get("vgl_consistent") and gmap["vgl_consistent"].passed)
        vgl_slam_ok = bool(gmap.get("vgl_vs_cuvslam") and gmap["vgl_vs_cuvslam"].passed)
        if (
            before and guard_ok and still_ok and vgl_cons_ok
            and vgl_pose.dist(before) <= ctol_m and vgl_pose.dyaw(before) <= ctol_deg
            and (pre_chk is None or pre_chk.verdict != "misaligned" or vgl_slam_ok)
        ):
            self.gates.append(Gate(
                name="confirms_current", passed=True,
                detail=f"cuVGL {vgl_pose} agrees with pose before try {before} "
                       f"({vgl_pose.dist(before):.2f} m / {vgl_pose.dyaw(before):.0f}°)",
            ))
            self._note(event="confirmed_current", pose=str(before), vgl=str(vgl_pose))
            self.be.reset_drift_history()
            self.applied = before
            if pre_chk is not None:
                self._add_overlay(pre_chk.overlay_path)
            self._step("geometric_judge", "cuVGL confirms current pose", f"confirmed {before}")
            return self._finish(
                True, "resolved_no_op",
                f"cuVGL confirms the current pose {before}; nothing changed",
            )

        # 3b. 核心一致性與距離安全上限
        ref_pose = dead_pose or before
        ref_label = "dead-reckoned" if dead_pose else "current"
        jump_m = round(vgl_pose.dist(ref_pose), 2) if ref_pose else 0.0
        max_auto_jump_m = float(self.acfg.get("conflict_m", 3.0))
        strict_core_ok = still_ok and vgl_cons_ok and vgl_slam_ok
        converged_gate = None
        if not strict_core_ok:
            converged_gate = self._cuvslam_converged_ok(vgls, gmap)
            if converged_gate is not None:
                self.gates.append(converged_gate)
                self.log(f"[recovery]   ✅ {converged_gate.name}: {converged_gate.detail}")
        core_ok = strict_core_ok or (converged_gate is not None)
        plausible_ok = bool(gmap.get("plausible") and gmap["plausible"].passed)

        # 若超過自動套用距離上限，標記為 conflict（不論牆面多好都交給人工看圖確認）
        vgl_consistent_or_conv = vgl_cons_ok or (converged_gate is not None)
        if ref_pose and vgl_consistent_or_conv and jump_m > max_auto_jump_m:
            self.conflict = {"vgl": vgl_pose, "ref": ref_pose, "ref_label": ref_label, "dist_m": jump_m}
            self.cands["vgl_t1"] = vgl_pose

        # 3c. 主線：cuVGL + cuVSLAM + 輪速合理性全過、且與目前位姿差距 <= plausible_base (1.0 m / 20°)
        #     → 直接放行（不讓桌椅／花台／玻璃 2D 牆面低分誤鎖）；大跳幅（> 1 m 或超出輪速）則進 3d 由 wall_match 把關。
        agree_m = float(self.acfg.get("judge_agree_m", 0.50))
        agree_deg = float(self.acfg.get("judge_agree_deg", 10.0))
        poses_agree = bool(before and vgl_pose.dist(before) <= agree_m and vgl_pose.dyaw(before) <= agree_deg)
        slam_xys = [v.cuvslam_xy for v in vgls if v.pose and v.cuvslam_xy is not None]
        slam_agrees_before = (
            before is not None
            and bool(slam_xys)
            and max(math.hypot(sx - before.x, sy - before.y) for sx, sy in slam_xys) <= agree_m
        )
        # 3b-confirm. 閉環修正誤報保護：guard=ok 且 cuVGL + cuVSLAM 雙獨立來源都收斂並吻合目前位姿
        #             （即使 5 秒前閉環修正前的舊 dead_reckoned 錨點角度差了 23-24° 導致 plausible 未過），
        #             直接確認現位、清掉短暫 drift 警報，不再拖去玻璃走廊跑 2D wall_match 誤鎖。
        if guard_ok and core_ok and poses_agree and slam_agrees_before and before is not None and not self.conflict:
            detail = (
                f"guard=ok with cuVGL+cuVSLAM 2/2 consensus agreeing with current pose {before} "
                f"(vgl diff {vgl_pose.dist(before):.2f}m/{vgl_pose.dyaw(before):.1f}°)"
            )
            self.gates.append(Gate(name="confirm_current_consensus", passed=True, detail=detail))
            self._note(event="confirm_current_consensus", pose=str(before), vgl=str(vgl_pose), plausible_ok=plausible_ok)
            self.be.reset_drift_history()
            self.applied = before
            if pre_chk is not None:
                self._add_overlay(pre_chk.overlay_path)
            self._step("geometric_judge", "cuVGL+cuVSLAM confirm current pose", f"PASS (confirmed): {before}")
            return self._finish(
                True, "resolved_no_op",
                f"cuVGL and cuVSLAM confirm current pose {before}; nothing changed",
            )
        # 3c. 主線：cuVGL + cuVSLAM + 輪速合理性（plausible）四個主閘門全過、非大距離跳躍（<= 1.2 m、<= 45°）且未超 3 m 上限
        #     → 直接放行套用（解決玻璃走廊 22° 角度飄移被 20° 門檻誤退回 2D wall_match 砍死）；
        #     大距離跳幅（> 1.2 m）或 core / plausible 未過時，仍進 3d 由 wall_match 把關＋產疊圖。
        primary_max_m = float(self.acfg.get("primary_max_dist_m", 1.2))
        primary_max_deg = float(self.acfg.get("primary_max_yaw_deg", 45.0))
        small_move = (before is None) or (vgl_pose.dist(before) <= primary_max_m and vgl_pose.dyaw(before) <= primary_max_deg)
        if core_ok and plausible_ok and small_move and not self.conflict:
            detail = (
                f"primary cuVGL+cuVSLAM+wheel consensus passed "
                f"(jump={jump_m:.2f}m from {ref_label}, wall_match not required)"
            )
            self._note(event="primary_consensus", pose=str(vgl_pose), jump_m=jump_m, guard_ok=guard_ok, poses_agree=poses_agree)
            if guard_ok and poses_agree and before is not None:
                self.gates.append(Gate(name="primary_consensus", passed=True, detail=detail))
                self.be.reset_drift_history()
                self.applied = before
                if pre_chk is not None:
                    self._add_overlay(pre_chk.overlay_path)
                self._step("geometric_judge", "primary cuVGL+cuVSLAM+wheel consensus", f"PASS (confirmed): {before}")
                return self._finish(
                    True, "resolved_no_op",
                    f"cuVGL and cuVSLAM confirm current pose {before}; nothing changed",
                )
            self.gates.append(Gate(name="primary_consensus", passed=True, detail=detail))
            self._step("geometric_judge", "primary cuVGL+cuVSLAM+wheel consensus", f"PASS: {detail}")
            return await self._apply_and_verify(
                vgl_pose,
                f"primary consensus passed: {detail}",
                run_post_wall=False,
                success_label="accepted and verified pose",
            )

        # 3d. 異常升級線（core 未過、超 3 m 上限、或超出輪速 plausible 範圍）→ 由 wall_match 同幀 PK 裁判＋產疊圖
        judge_ok = False
        judge_detail = ""
        if wall_bundle is not None and before is not None:
            matcher, pts_base, wcfg = wall_bundle
            cur_s, vgl_s, cmp_png = await asyncio.to_thread(
                matcher.compare_poses,
                (before.x, before.y, before.yaw_deg),
                (vgl_pose.x, vgl_pose.y, vgl_pose.yaw_deg),
                pts_base,
                overlay_path=self._overlay_path("compare"),
                cur_label="Current",
                cand_label="cuVGL",
            )
            self._add_overlay(cmp_png)
            judge_hit20 = float(wcfg.get("judge_min_hit20", wcfg.get("ok_hit20", 0.55)))
            judge_mean = float(wcfg.get("judge_max_mean_dist_m", wcfg.get("ok_mean_dist_m", 0.22)))
            min_gain = float(wcfg.get("judge_min_gain", 0.15))
            gain = vgl_s.hit_20cm - cur_s.hit_20cm
            vgl_fits = vgl_s.hit_20cm >= judge_hit20 and vgl_s.mean_dist_m <= judge_mean
            scores_str = (
                f"Current hit20={cur_s.hit_20cm*100:.1f}%/mean={cur_s.mean_dist_m:.2f}m vs "
                f"cuVGL hit20={vgl_s.hit_20cm*100:.1f}%/mean={vgl_s.mean_dist_m:.2f}m"
            )

            self._note(
                event="wall_judge",
                cur_hit20=cur_s.hit_20cm, cur_mean_dist=cur_s.mean_dist_m,
                vgl_hit20=vgl_s.hit_20cm, vgl_mean_dist=vgl_s.mean_dist_m,
                gain=round(gain, 4), jump_m=jump_m,
                core_ok=core_ok, plausible_ok=plausible_ok,
                poses_agree=poses_agree,
                overlay=cmp_png,
            )

            if not core_ok:
                judge_ok = False
                judge_detail = f"core cuVGL consistency/cuVSLAM gates failed ({scores_str})"
            elif self.conflict:
                judge_ok = False
                judge_detail = f"jump {jump_m:.2f} m > auto limit {max_auto_jump_m:.1f} m ({scores_str})"
            elif not vgl_fits:
                judge_ok = False
                judge_detail = (
                    f"cuVGL pose does not fit walls strongly "
                    f"(need hit20>={judge_hit20*100:.0f}% & mean<={judge_mean:.2f}m; {scores_str})"
                )
            elif gain < min_gain:
                judge_ok = False
                judge_detail = (
                    f"plausible gate failed and wall gain {gain*100:+.1f}% < {min_gain*100:.0f}% ({scores_str})"
                )
            else:
                judge_ok = True
                judge_detail = (
                    f"wall_match escalation passed: cuVGL fits walls strongly "
                    f"({scores_str}, gain={gain*100:+.1f}%, jump={jump_m:.2f}m)"
                )
            self.gates.append(Gate(name="wall_judge", passed=judge_ok, detail=judge_detail))
        else:
            judge_ok = False
            judge_detail = "wall_match unavailable; policy gates rejected"
            self.gates.append(Gate(name="wall_judge", passed=judge_ok, detail=judge_detail))

        self._step("geometric_judge", "wall_match escalation judge", f"{'PASS' if judge_ok else 'REJECT'}: {judge_detail}")
        if not judge_ok:
            undo_err = await self._undo_if_moved(before)
            msg = f"rejected cuVGL pose {vgl_pose}: {judge_detail}{undo_err}"
            return self._finish(
                False, "needs_human_confirm", msg,
                force_lock=True, lock_reason=judge_detail,
            )

        # ── State 4: APPLY_AND_VERIFY（越權覆寫輪速的大跳幅，必跑 post-apply wall_match 驗收） ──
        return await self._apply_and_verify(
            vgl_pose,
            f"FSM wall_match escalation passed: {judge_detail}",
            run_post_wall=(wall_bundle is not None),
            success_label="accepted and verified pose",
        )


async def agentic_recover(backend, svc, policy, decider=None, log=print, problem: str = "",
                          use_hourly_budget: bool = True) -> RelocResult:
    """確定性重定位入口（維持既有簽名相容，decider 參數保留供呼叫端相容但不再使用 LLM）。"""
    if use_hourly_budget and not policy.budget_left():
        raise RobotError("Auto-relocalization budget used up for this hour; a person must relocalize.")
    fsm = RecoveryFSM(backend, svc, policy, log)
    backend.expect_vgl(True)
    backend.clear_unexpected_vgl()
    backend.freeze_anchors = True
    svc.dropped_vgl.clear()
    policy.history.append(time.monotonic())
    try:
        return await fsm.run(problem)
    finally:
        backend.freeze_anchors = False
        backend.expect_vgl(False)
        backend.clear_unexpected_vgl()
        fsm.write_log(problem)

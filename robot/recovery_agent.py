"""Agent 接手重新定位：定位失敗時，由 agent 代替人想辦法，一個方法沒用就換下一個，真的不行才找人。

對應 NV 投影片的分層：
  System 2  RecoveryPlanner（NOOA Predict）：每一輪看「目前狀況＋前鏡頭畫面」，從技能清單選一個並說明理由
  System 1  RecoverySession 的技能：確定性程式，每個都自帶安全檢查，回傳結構化的結果
              relocalize_here / wait_for_vgl / turn_and_try / shift_and_try / scan_fixed / ask_human
  System 0  Nav2 /spin、/drive_on_heading、/backup → 馬達

原則（NOOA：模型提出，確定性程式驗證）：
  - 模型只能選技能和參數。agentic_recover 先用 validate() 檢查（角度、距離在清單內、
    不重複試過或被擋的方向、不超過累計轉角／移動／步數／時間預算），不合格就退回給模型並說明原因。
  - 位置能不能套用，永遠由 RelocalizationPolicy 的四道檢查和套用後驗證決定。模型不能指定位置。
  - 每個技能都在車子靜止時才觸發 cuVGL，而且只收靜止之後拍的影像算出的結果。
  - 模型掛掉、或連續給出不合格的決定 → 改用固定流程（scan_fixed），再不行就交給人。
  - 預算用完 → 強制交給人：停車，附上試過什麼和候選位置。
  - 2026-12-01 實車教訓（地圖位置被寫成錯 5 m）：
      * 沒通過檢查時「只還原這次被改動的地方」（回到這次嘗試前的地圖位置），不再每次都把推算位置寫回去；
        推算位置本身可能已經錯了，一直寫回去會把錯誤寫得更牢、還把 SLAM 拉過去。
      * cuVGL 自己很一致、卻跟推算位置差超過 conflict_m：不是小偏差，是「推算錯」或「cuVGL 錯」二選一，
        程式分不出來 → 停下來交給人看對照圖（附兩個候選），不再繼續試。
      * 觸發 cuVGL 前先看正前方深度：太近（對著牆、紙箱）就不觸發，請 agent 先轉向或移動。
      * 每次修復寫一行到 runs/recovery/<日期>.jsonl：每一步、每道檢查、每次寫入 /initialpose 的位置和原因。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from nooa import Agent, Image, strategy
from nooa.strategies import PredictStrategy

from robot.backend import RobotError
from robot.paths import project_path
from robot.model_call import model_call
from robot.localization import (Gate, Pose, RelocResult, VglResult, _dead, _vgl_pair, _wheel_yaw_deg,
                                _wrap)
from robot.scan import FixedScan


# ── 給模型看的狀況，與模型要交出來的決定 ─────────────────────────
class StepRecord(BaseModel):
    step: int
    skill: str
    args: dict
    reason: str
    outcome: str                   # 結果摘要（給模型下一輪看）


class Observation(BaseModel):
    problem: str = Field(description="Why localization was declared unhealthy.")
    vgl_searching: bool = Field(description="cuVGL is still searching in the background (it cannot be stopped).")
    heading_deg: float = Field(description="Current heading relative to where recovery started; positive = left.")
    tried_headings_deg: list[float]
    blocked: list[str] = Field(description="Moves that Nav2 refused because they would collide.")
    turned_total_deg: float
    shifted_total_m: float
    steps_left: int
    seconds_left: int
    history: list[StepRecord]
    allowed_turn_angles_deg: list[int]
    allowed_shift_distances_m: list[float]
    turn_budget_left_deg: float
    shift_budget_left_m: float


class RecoveryAction(BaseModel):
    skill: Literal["relocalize_here", "wait_for_vgl", "turn_and_try", "shift_and_try", "scan_fixed", "ask_human"]
    direction: Literal["left", "right", "forward", "backward"] | None = Field(
        None, description="left/right for turn_and_try, forward/backward for shift_and_try.")
    angle_deg: int | None = Field(None, description="turn_and_try: one of allowed_turn_angles_deg.")
    distance_m: float | None = Field(None, description="shift_and_try: one of allowed_shift_distances_m.")
    wait_s: int | None = Field(None, description="wait_for_vgl: seconds to wait.")
    reason: str = Field(description="One or two sentences: what you see or learned that makes this the best next step.")


class RecoveryPlanner(Agent):
    """You are the recovery planner of a warehouse robot whose localization just failed. A person used to
    walk over and fix this; you do it instead. The visual localizer (cuVGL) matches camera images against a
    map of visual features recorded earlier, then cuVSLAM confirms. Matching works on distinctive, static,
    textured things (shelves, racks, desks, posters, doorways, machines) and fails on blank walls, glass,
    plain cardboard boxes close to the camera, people, or dark/over-exposed views. Even a match can be
    rejected by safety checks (two tries disagree, cuVGL and cuVSLAM disagree, or the pose is implausibly far
    from where wheel odometry says the robot is). You never set the pose yourself; you only choose how to
    get a good view, and the checks decide."""

    @strategy(PredictStrategy())
    async def decide(self, image: Image, observation: Observation) -> RecoveryAction:
        """`image` is the robot's forward camera now (left of image = robot's left). Choose ONE next skill:
        - relocalize_here: try cuVGL again without moving. Useful once after a near miss (e.g. checks
          disagreed slightly); useless to repeat many times on the same view.
        - wait_for_vgl: only when vgl_searching is true; wait wait_s seconds for its background result.
        - turn_and_try: turn in place (direction left/right, angle_deg from allowed_turn_angles_deg) toward
          a view with more distinctive static features, then try. Do not return to a tried or blocked heading.
        - shift_and_try: drive straight forward/backward distance_m (from allowed_shift_distances_m), then try.
          Use when the camera is too close to a plain surface or turning alone has not helped.
        - scan_fixed: run the fixed pattern (left 45, right 90) if you have no better idea.
        - ask_human: stop and hand over to a person, when nothing reasonable is left or budgets are nearly gone.
        Learn from `history`: do not repeat what already failed the same way. Stay within the budgets."""
        ...


class LlmDecider:
    def __init__(self, llm):
        self.llm = llm

    async def decide(self, obs: Observation, image_path: Path) -> RecoveryAction:
        return await RecoveryPlanner(llm=self.llm).decide(Image.from_file(str(image_path)), obs)


# ── System 1：技能 ───────────────────────────────────────────────
class Attempt(BaseModel):
    accepted: bool
    matched: bool
    gates: list[Gate]
    summary: str


class RecoverySession:
    """一次重新定位的狀態與技能。所有朝向都相對於開始時（度，正值向左）。"""

    def __init__(self, backend, svc, policy, log=print):
        self.be, self.svc, self.policy, self.log = backend, svc, policy, log
        self.cfg = policy.cfg
        self.acfg = policy.cfg["agent"]
        self.cands: dict[str, Pose] = {}
        self.gates: list[Gate] = []
        self.heading = 0.0
        self.tried: list[float] = []
        self.blocked: list[str] = []
        self.turned = 0.0
        self.shifted = 0.0
        self.fixed_used = False
        self.y0: float | None = None
        self.still: float | None = None
        self.n_try = 0
        self.applied: Pose | None = None
        self.conflict: dict | None = None            # cuVGL 很一致、卻跟推算位置差很多（交給人選）
        self._did_undo = False                       # 拒絕嘗試後曾用 /initialpose 退回 before（會把 guard 洗成 ok）
        self._undo_min_est = 0                       # 退回後應至少看到的 pose_estimates 數值
        self.journal: list[dict] = []                # 寫進 runs/recovery/*.jsonl

    def _note(self, **kw) -> None:
        self.journal.append({"t": time.strftime("%H:%M:%S"), **kw})

    async def _apply(self, pose: Pose, why: str) -> None:
        """所有寫入 /initialpose 都經過這裡，紀錄位置和原因。"""
        self.log(f"[agent]   寫入位置 {pose}：{why}")
        self._note(event="apply", pose=pose.model_dump() if hasattr(pose, "model_dump") else vars(pose), why=why)
        await self.svc.apply(pose)

    async def _front_depth(self) -> float | None:
        """正前方（畫面中央那塊）的深度中位數；拿不到就回 None（不擋）。"""
        try:
            r = await self.be.capture_rgbd(Path(self.acfg["image_dir"]) / "depth_check")
            import numpy as np
            d = r["depth"]
            arr = np.frombuffer(d["data"].tobytes(), dtype=np.float32 if d["data"].typecode == "f" else np.uint16)
            arr = arr.reshape(d["height"], d["width"]).astype(np.float64) * d["scale"]
            h, w = arr.shape
            c = arr[int(h * 0.35):int(h * 0.65), int(w * 0.4):int(w * 0.6)]
            c = c[np.isfinite(c) & (c > 0.05)]
            return float(np.median(c)) if c.size else None
        except Exception as e:                        # 拿不到深度不影響修復，只是少了這個檢查
            self.log(f"[agent]   拿不到正前方深度（{e!r}），略過太近的檢查")
            return None

    async def _view_too_close(self) -> str | None:
        lim = self.acfg.get("min_view_depth_m")
        if not lim:
            return None
        d = await self._front_depth()
        self._note(event="view_check", front_depth_m=None if d is None else round(d, 2), limit_m=lim)
        if d is not None and d < lim:
            return (f"camera view too close: {d:.2f} m straight ahead (< {lim} m, e.g. a wall or boxes); "
                    "cuVGL not triggered, turn or shift to a more open view first")
        return None

    # 共用：在目前位置取 cuVGL ×2 → 四道檢查 → 都過就套用並驗證
    async def _try(self, timeout=None, first: VglResult | None = None) -> Attempt:
        if first is None:
            why = await self._view_too_close()
            if why:
                self.tried.append(round(self.heading, 1))
                return Attempt(accepted=False, matched=False, gates=[], summary=why)
        self.n_try += 1
        tag = f"t{self.n_try}_"
        self.tried.append(round(self.heading, 1))
        before = self.svc.current_pose()               # 這次嘗試前的地圖位置（沒過檢查就還原成這個）
        vgls = await _vgl_pair(self.svc, self.policy, self.log, self.cands, self.still, tag,
                               timeout=timeout, first=first)
        dead_pose, wheel_dist = _dead(self.be, self.cands, self.log)
        gates = self.policy.evaluate(vgls, dead_pose, wheel_dist)
        moving = self.svc.moving()
        gates[0] = Gate(name="still", passed=not moving,
                        detail="robot moved during cuVGL" if moving else "robot stayed still during cuVGL")
        self.gates = gates
        matched = any(v.pose for v in vgls)
        for g in gates:
            self.log(f"[agent]   {'✅' if g.passed else '❌'} {g.name}: {g.detail}")
        self._note(event="try", n=self.n_try, heading=round(self.heading, 1),
                   vgl=[None if not v.pose else str(v.pose) for v in vgls],
                   cuvslam=[v.cuvslam_xy for v in vgls], dead_reckoned=str(dead_pose), wheel_dist_m=round(wheel_dist, 2),
                   gates=[{"name": g.name, "passed": g.passed, "detail": g.detail} for g in gates])
        # 兩個獨立來源吻合就算對：cuVGL（兩次一致）跟現在的地圖位置一樣 → 定位本來就沒壞，不改動任何位置
        # （2026-12-02：假警報後 cuVGL 連兩次都在 8 cm 內，卻因為等 cuVSLAM 確認而失敗、要人重開 Perceptor）
        # 跟「這次嘗試之前」的地圖位置比：cuVGL 的提示會讓 cuVSLAM 把地圖位置拉過去，之後的位置不是獨立來源
        # （測試：誤配對 2 m 時，嘗試後的地圖位置已經被拉到錯的地方，跟 cuVGL 當然一致）。
        # 而且 guard 本身要正常：guard 也在拒絕 SLAM（jump/tilt）時只確認不套用，它會一直卡在那個狀態。
        cur = before
        got = [v.pose for v in vgls if v.pose]
        g0 = {g.name: g for g in gates}
        guard_ok = self.be.localization_health().get("reason") in ("ok", "localized", "settled")
        ctol_m, ctol_deg = self.acfg.get("confirm_tol_m", 0.25), self.acfg.get("confirm_tol_deg", 6.0)
        if cur and got and guard_ok and g0.get("vgl_consistent") and g0["vgl_consistent"].passed \
                and got[-1].dist(cur) <= ctol_m and got[-1].dyaw(cur) <= ctol_deg:
            gates.append(Gate(name="confirms_current", passed=True,
                              detail=f"cuVGL {got[-1]} is {got[-1].dist(cur):.2f} m / {got[-1].dyaw(cur):.0f}° from the "
                                     f"map pose before this try {cur} (tol {ctol_m} m / {ctol_deg}°), guard ok"))
            self._note(event="confirmed_current", pose=str(cur), vgl=str(got[-1]))
            self.be.reset_drift_history()
            self.applied = cur
            return Attempt(accepted=True, matched=True, gates=gates,
                           summary=f"cuVGL confirms the current pose {cur}; nothing changed")
        if all(g.passed for g in gates):
            last = next(v.pose for v in reversed(vgls) if v.pose)
            await self._apply(last, "all checks passed")
            ok, why = await self.svc.verify(last)
            gates.append(Gate(name="verify_after_apply", passed=ok, detail=why))
            if ok:
                self.applied = last
                return Attempt(accepted=True, matched=True, gates=gates, summary=f"accepted cuVGL pose {last}")
        failed = [f"{g.name} ({g.detail})" for g in gates if not g.passed]
        summary = ("no cuVGL match" if not matched else "matched but rejected") + ": " + "; ".join(failed)
        # 很一致、卻離推算位置很遠：推算錯還是 cuVGL 錯，程式分不出來 → 交給人看圖選
        g = {x.name: x for x in gates}
        got = [v.pose for v in vgls if v.pose]
        if got and dead_pose and g.get("vgl_consistent") and g["vgl_consistent"].passed:
            far = got[-1].dist(dead_pose)
            if far > self.acfg.get("conflict_m", 3.0):
                self.conflict = {"vgl": got[-1], "dead_reckoned": dead_pose, "dist_m": round(far, 2)}
                self.cands[f"vgl_t{self.n_try}"] = got[-1]
                summary += (f"; CONFLICT: cuVGL agrees with itself on {got[-1]} but that is {far:.1f} m from the "
                            f"dead-reckoned {dead_pose}; one of them is wrong")
        # cuVGL 配對時，cuVSLAM 可能已經把地圖位置移走：只還原這次被改動的部分（回到嘗試前），
        # 不把推算位置寫回去（推算位置本身可能錯）。apply 會先等 cuVSLAM 定位結束，不會打斷它
        now = self.svc.current_pose()
        if before and now and (now.dist(before) > 0.10 or now.dyaw(before) > 3.0):
            try:
                est_before = self.be.guard_pose_estimates() if hasattr(self.be, "guard_pose_estimates") else 0
                await self._apply(before, f"undo: the map pose moved {now.dist(before):.2f} m during a rejected try")
                self._did_undo = True
                # 讓 /planar_map_odom/status（1 Hz）同步上新的 pose_estimates，避免鎖定門檻差 1 筆
                if hasattr(self.be, "guard_pose_estimates"):
                    deadline = time.monotonic() + 1.5
                    while time.monotonic() < deadline and self.be.guard_pose_estimates() <= est_before:
                        await asyncio.sleep(0.1)
                    self._undo_min_est = max(self._undo_min_est, self.be.guard_pose_estimates(), est_before + 1)
            except RobotError as e:
                summary += f"; could not undo the pose change: {e}"
        if self.svc.dropped_vgl:
            summary += f"; dropped {len(self.svc.dropped_vgl)} results from images taken while moving"
        return Attempt(accepted=False, matched=matched, gates=gates, summary=summary)

    def _update_heading(self):
        y = _wheel_yaw_deg(self.be)
        if y is not None and self.y0 is not None:
            new = _wrap(y - self.y0)
            self.turned += abs(_wrap(new - self.heading))
            self.heading = new

    async def start(self) -> None:
        if self.svc.goal_active():
            await self.be.cancel()
        self.still = await self.svc.wait_still()
        self.y0 = _wheel_yaw_deg(self.be)

    # ── 技能 ──
    async def relocalize_here(self) -> Attempt:
        self.still = await self.svc.wait_still(settle_s=self.cfg["scan"]["settle_s"])
        return await self._try()

    async def wait_for_vgl(self, wait_s: int) -> Attempt:
        v = await self.svc.trigger_vgl(timeout=wait_s, publish=False, accept_after=self.still)
        self.log(f"[agent] 背景 cuVGL：{v.pose}")
        if not v.pose:
            return Attempt(accepted=False, matched=False, gates=[], summary=f"no background result within {wait_s} s")
        if v.pose:
            self.cands[f"vgl_bg{self.n_try + 1}"] = v.pose
        return await self._try(first=v)

    async def turn_and_try(self, angle_deg: float) -> Attempt:
        target = self.heading + angle_deg
        try:
            await self.be.spin(angle_deg)
        except RobotError as e:
            self.blocked.append(f"turn to heading {target:+.0f}°")
            self.still = await self.svc.wait_still(settle_s=self.cfg["scan"]["settle_s"])
            self._update_heading()
            return Attempt(accepted=False, matched=False, gates=[], summary=f"turn blocked: {e}")
        self.still = await self.svc.wait_still(settle_s=self.cfg["scan"]["settle_s"])
        self._update_heading()
        return await self._try(timeout=self.cfg["scan"]["vgl_timeout_s"])

    async def shift_and_try(self, distance_m: float) -> Attempt:
        try:
            await self.be.shift(distance_m)
        except RobotError as e:
            self.blocked.append(f"{'forward' if distance_m > 0 else 'backward'} {abs(distance_m):.1f} m "
                                f"at heading {self.heading:+.0f}°")
            self.still = await self.svc.wait_still(settle_s=self.cfg["scan"]["settle_s"])
            return Attempt(accepted=False, matched=False, gates=[], summary=f"shift blocked: {e}")
        self.shifted += abs(distance_m)
        self.tried = []                    # 換了位置，之前試過的朝向不再算數
        self.still = await self.svc.wait_still(settle_s=self.cfg["scan"]["settle_s"])
        self._update_heading()
        return await self._try(timeout=self.cfg["scan"]["vgl_timeout_s"])

    async def scan_fixed(self) -> Attempt:
        self.fixed_used = True
        last = Attempt(accepted=False, matched=False, gates=[], summary="fixed pattern had nothing new to try")
        for target in FixedScan(self.cfg["scan"]).headings:
            if any(abs(_wrap(target - t)) <= 10 for t in self.tried):
                continue
            angle = _wrap(target - self.heading)
            if self.turned + abs(angle) > self.acfg["max_total_turn_deg"]:
                break
            angle = max(-90.0, min(90.0, angle))
            self.log(f"[agent]   固定順序：轉 {angle:+.0f}° 到朝向 {target:+.0f}°")
            last = await self.turn_and_try(angle)
            if last.accepted:
                return last
        return last

    # ── 結束 ──
    def result(self, accepted: bool, reason: str, steps: list[StepRecord]) -> RelocResult:
        if accepted:
            if hasattr(self.be, "clear_human_relocalize_lock"):
                self.be.clear_human_relocalize_lock()
        elif self.conflict or self._did_undo:
            # 2026-12-09：衝突拒絕或 undo 寫回 /initialpose 後，guard 會被洗成 reason=ok；
            # 必須鎖住導航直到操作員從外部確認重設位置（pose_estimates 再次增加），否則車會帶著數公尺誤差照開
            if hasattr(self.be, "lock_needs_human_relocalize"):
                lock_why = (
                    f"cuVGL conflict ({self.conflict['dist_m']} m from dead-reckoned)"
                    if self.conflict else "rejected recovery restored unverified pose"
                )
                self.be.lock_needs_human_relocalize(
                    lock_why, min_pose_estimates=self._undo_min_est if self._did_undo else None
                )
        if not accepted and self.conflict:
            c = self.conflict
            reason = (f"cuVGL consistently says {c['vgl']}, {c['dist_m']} m from the dead-reckoned "
                      f"{c['dead_reckoned']}: one of them is wrong and the checks cannot tell which. A person must "
                      "compare the camera view with both on the map and apply the right one. (" + reason + ")")
        if not accepted and self.be.vgl_searching():
            reason += ("; cuVGL is STILL searching in the background and cannot be stopped: keep the robot "
                       "still (driving is refused until it finishes), or restart Perceptor")
        self.final = {"accepted": accepted, "reason": reason, "candidates": {k: str(v) for k, v in self.cands.items()},
                      "steps": [s.model_dump() for s in steps]}
        return RelocResult(accepted=accepted, applied=self.applied if accepted else self.cands.get("dead_reckoned"),
                           candidates=self.cands, gates=self.gates, reason=reason,
                           scan=[s.model_dump() for s in steps])

    def write_log(self, problem: str) -> None:
        """每次修復一行 JSON：runs/recovery/<日期>.jsonl（事後查「為什麼位置被改成這樣」）。"""
        try:
            d = project_path(self.acfg.get("log_dir", "runs/recovery"))
            d.mkdir(parents=True, exist_ok=True)
            rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "problem": problem,
                   **getattr(self, "final", {"accepted": False, "reason": "ended without a result"}),
                   "events": self.journal}
            with open(d / f"{time.strftime('%Y%m%d')}.jsonl", "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except Exception as e:
            self.log(f"[agent] 寫修復紀錄失敗：{e!r}")


# ── System 2 迴圈 ────────────────────────────────────────────────
def validate(a: RecoveryAction, s: RecoverySession) -> str | None:
    """模型的決定能不能執行？不能就回傳原因（會原樣告訴模型）。"""
    ac = s.acfg
    if a.skill == "turn_and_try":
        if a.direction not in ("left", "right"):
            return "turn_and_try needs direction left or right"
        if a.angle_deg not in ac["turn_angles_deg"]:
            return f"angle_deg must be one of {ac['turn_angles_deg']}"
        target = s.heading + (a.angle_deg if a.direction == "left" else -a.angle_deg)
        if any(abs(_wrap(target - t)) <= 10 for t in s.tried):
            return f"heading {target:+.0f}° was already tried here"
        if any(f"heading {target:+.0f}°" in b for b in s.blocked):
            return f"turning to heading {target:+.0f}° was blocked"
        if s.turned + a.angle_deg > ac["max_total_turn_deg"]:
            return f"turn budget left is {ac['max_total_turn_deg'] - s.turned:.0f}°"
    elif a.skill == "shift_and_try":
        if a.direction not in ("forward", "backward"):
            return "shift_and_try needs direction forward or backward"
        if a.distance_m is None or not any(abs(a.distance_m - d) < 1e-6 for d in ac["shift_distances_m"]):
            return f"distance_m must be one of {ac['shift_distances_m']}"
        if s.shifted + a.distance_m > ac["max_total_shift_m"] + 1e-6:
            return f"shift budget left is {ac['max_total_shift_m'] - s.shifted:.2f} m"
        d = f"{a.direction} {a.distance_m:.1f} m at heading {s.heading:+.0f}°"
        if d in s.blocked:
            return f"{d} was blocked"
    elif a.skill == "wait_for_vgl":
        if not s.be.vgl_searching():
            return "cuVGL is not searching, there is nothing to wait for"
        if not a.wait_s or a.wait_s <= 0 or a.wait_s > ac["max_wait_s"]:
            return f"wait_s must be 1..{ac['max_wait_s']}"
    elif a.skill == "scan_fixed":
        if s.fixed_used:
            return "scan_fixed was already used"
    elif a.skill == "relocalize_here":
        here = sum(1 for t in s.tried if abs(_wrap(t - s.heading)) <= 10)
        if here >= 2:
            return "already tried twice at this heading and position; move or turn first"
    return None


async def _run(a: RecoveryAction, s: RecoverySession) -> Attempt:
    if a.skill == "relocalize_here":
        return await s.relocalize_here()
    if a.skill == "wait_for_vgl":
        return await s.wait_for_vgl(a.wait_s)
    if a.skill == "turn_and_try":
        return await s.turn_and_try(a.angle_deg if a.direction == "left" else -a.angle_deg)
    if a.skill == "shift_and_try":
        return await s.shift_and_try(a.distance_m if a.direction == "forward" else -a.distance_m)
    if a.skill == "scan_fixed":
        return await s.scan_fixed()
    raise ValueError(a.skill)


def _args(a: RecoveryAction) -> dict:
    return {k: v for k, v in a.model_dump(exclude={"skill", "reason"}).items() if v is not None}


async def agentic_recover(backend, svc, policy, decider, log=print, problem: str = "",
                          use_hourly_budget: bool = True) -> RelocResult:
    """定位不健康時呼叫。agent 一步一步想辦法；成功回 accepted=True，否則已還原並停著，等人處理。
    decider：有 async decide(Observation, image_path) -> RecoveryAction 的物件（LlmDecider，或測試用的假的）。
    use_hourly_budget：沒人下指令、程式自己修的時候用「每小時最多幾次」，修太多次就逼人來看。
      操作員 agent 傳 False：它有人在下指令，改用「每句話最多幾次」（robot/agent.py）。"""
    if use_hourly_budget and not policy.budget_left():
        raise RobotError("Auto-relocalization budget used up for this hour; a person must relocalize.")
    s = RecoverySession(backend, svc, policy, log)
    ac = s.acfg
    t_end = time.monotonic() + ac["time_budget_s"]
    steps: list[StepRecord] = []
    await s.start()
    backend.expect_vgl(True)
    backend.clear_unexpected_vgl()
    backend.freeze_anchors = True
    svc.dropped_vgl.clear()
    policy.history.append(time.monotonic())
    try:
        stuck = backend.cuvslam_stuck()
        if stuck:
            return s.result(False, f"{stuck}; handing over to a person", steps)
        _dead(backend, s.cands, log)
        # 第 0 步固定：人來處理時第一件事也是「原地再試一次」，不用花一次模型呼叫
        try:
            att = await s.relocalize_here()
        except RobotError as e:
            att = Attempt(accepted=False, matched=False, gates=[], summary=f"error: {e}")
        steps.append(StepRecord(step=0, skill="relocalize_here", args={}, reason="first try, no model needed",
                                outcome=att.summary))
        log(f"[agent] 第 0 步 relocalize_here → {att.summary}")
        if att.accepted:
            return s.result(True, att.summary, steps)
        if s.conflict:
            return s.result(False, "stopped at the conflict; handing over to a person", steps)

        invalid = 0
        fallback_used = False
        for i in range(1, ac["max_steps"] + 1):
            stuck = backend.cuvslam_stuck()
            if stuck:                                     # 什麼方法都需要 cuVSLAM 確認：卡住就別再試
                return s.result(False, f"{stuck}; handing over to a person", steps)
            left = int(t_end - time.monotonic())
            if left <= 0:
                return s.result(False, "time budget used up; handing over to a person", steps)
            obs = Observation(
                problem=problem or "localization unhealthy", vgl_searching=backend.vgl_searching(),
                heading_deg=round(s.heading, 1), tried_headings_deg=s.tried, blocked=s.blocked,
                turned_total_deg=round(s.turned, 1), shifted_total_m=round(s.shifted, 2),
                steps_left=ac["max_steps"] - i + 1, seconds_left=left, history=steps,
                allowed_turn_angles_deg=ac["turn_angles_deg"], allowed_shift_distances_m=ac["shift_distances_m"],
                turn_budget_left_deg=round(ac["max_total_turn_deg"] - s.turned, 1),
                shift_budget_left_m=round(ac["max_total_shift_m"] - s.shifted, 2))
            source = "agent"
            try:
                img = await backend.snapshot(Path(ac["image_dir"]) / f"{time.strftime('%Y%m%d_%H%M%S')}_step{i}.jpg")
                # deepseek 格式錯會自動重試；實測一次決策可能拖到 170 s，所以每次決策限時，逾時就改用固定流程
                a = await model_call(decider.decide(obs, img), ac.get("decide_timeout_s", 40))
            except Exception as e:                        # 沒畫面或模型掛掉：不能卡住
                log(f"[agent] 模型無法決定（{e!r}），改用固定流程")
                a = RecoveryAction(skill="scan_fixed" if not s.fixed_used else "ask_human",
                                   reason=f"model unavailable: {e!r}")
                source = "fallback"
            why = validate(a, s)
            if why:
                invalid += 1
                steps.append(StepRecord(step=i, skill=a.skill, args=_args(a), reason=a.reason,
                                        outcome=f"REJECTED before running: {why}"))
                log(f"[agent] 第 {i} 步 {a.skill} {_args(a)} 被擋下：{why}")
                if invalid < ac["max_invalid"]:
                    continue
                if fallback_used or s.fixed_used:
                    return s.result(False, "model kept proposing invalid steps; handing over to a person", steps)
                a = RecoveryAction(skill="scan_fixed", reason="model kept proposing invalid steps")
                source = "fallback"
                fallback_used = True
            invalid = 0
            if a.skill == "ask_human":
                steps.append(StepRecord(step=i, skill="ask_human", args={}, reason=a.reason, outcome="stopped"))
                log(f"[agent] 第 {i} 步 ask_human：{a.reason}")
                return s.result(False, f"agent handed over to a person: {a.reason}", steps)
            log(f"[agent] 第 {i} 步 {a.skill} {_args(a)}（{source}）：{a.reason}")
            try:
                att = await _run(a, s)
            except RobotError as e:                        # 例如 cuVSLAM 卡住、不能觸發或不能套用
                att = Attempt(accepted=False, matched=False, gates=[], summary=f"error: {e}")
            steps.append(StepRecord(step=i, skill=a.skill, args=_args(a), reason=f"[{source}] {a.reason}",
                                    outcome=att.summary))
            log(f"[agent]   → {att.summary}")
            if att.accepted:
                return s.result(True, att.summary, steps)
            if s.conflict:
                return s.result(False, "stopped at the conflict; handing over to a person", steps)
        return s.result(False, f"used all {ac['max_steps']} steps; handing over to a person", steps)
    finally:
        backend.freeze_anchors = False
        backend.expect_vgl(False)
        backend.clear_unexpected_vgl()
        s.write_log(problem)

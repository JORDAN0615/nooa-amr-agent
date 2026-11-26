"""自動重新定位：偵測定位跑掉 → 停車 → 觸發 cuVGL → 五道檢查 → 套用或還原。

參考 ~/.claude/skills/amr-relocalize（手動流程）與 2026-11-26 的實際事件，但全部走 rosbridge，
跟 Ros2Backend 共用同一條連線，不經 SSH。

為什麼要「檢查之後還可能還原」：cuVGL 的結果會自動送進 cuVSLAM（launch 裡 remap 到 initial_pose），
planar_map_odom 看到 "Successfully localized" 也會在 5 s 內直接接受。所以觸發本身就會套用位置，
無法「先看再決定」。檢查不過時，要把位置主動設回觸發前推算的位置，然後交給人。

分工（NOOA safety：模型可以提議，外部動作是否可接受由確定性程式決定）：
  LocalizationService  感測與動作（觸發 VGL、套用 /initialpose、驗證）
  RelocalizationPolicy 純 Python 規則：靜止、VGL 一致、VGL 與 cuVSLAM 一致、跟輪子推算合理，都過才套用；
                       套用後再驗證。沒有 LLM 參與
  recover_localization orchestration：停車 → 觸發 ×2 → 檢查 → 套用並驗證，或還原並交給人
"""
from __future__ import annotations

import asyncio
import math
import re
import time
from collections import deque
from dataclasses import dataclass, field

from pydantic import BaseModel

from robot.backend import RobotError
from robot.ros2_backend import quaternion_to_yaw, yaw_to_quaternion


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class Pose(BaseModel):
    x: float
    y: float
    yaw_deg: float

    def dist(self, o: "Pose") -> float:
        return math.hypot(self.x - o.x, self.y - o.y)

    def dyaw(self, o: "Pose") -> float:
        return abs(_wrap_deg(self.yaw_deg - o.yaw_deg))

    def __str__(self) -> str:
        return f"({self.x:.2f}, {self.y:.2f}, {self.yaw_deg:.0f}°)"


class VglResult(BaseModel):
    pose: Pose | None
    cuvslam_xy: tuple[float, float] | None
    seconds: float | None


class Gate(BaseModel):
    name: str
    passed: bool
    detail: str


class RelocResult(BaseModel):
    accepted: bool
    applied: Pose | None          # 最後套用的位置（接受時是 VGL，拒絕時是還原的推算位置）
    candidates: dict[str, Pose]   # 推算位置、每次 VGL 的結果
    gates: list[Gate]
    reason: str


# ── 感測與動作 ──────────────────────────────────────────────────
class LocalizationService:
    """掛在 Ros2Backend 上，共用 rosbridge 連線與 TF 緩衝。"""

    def __init__(self, backend):
        self.be = backend
        self.cfg = backend.cfg["relocalization"]
        self.t = self.cfg["topics"]
        self.ros = backend.ros
        self._rosout: deque = deque(maxlen=500)
        self._vgl: list[tuple[float, dict]] = []
        self._odom: dict | None = None

    async def start(self) -> None:
        self.ros.on_message("/rosout", lambda m: self._rosout.append((time.monotonic(), m)))
        await self.ros.subscribe("/rosout", "rcl_interfaces/msg/Log")
        self.ros.on_message(self.t["vgl_pose"], lambda m: self._vgl.append((time.monotonic(), m)))
        await self.ros.subscribe(self.t["vgl_pose"], "geometry_msgs/msg/PoseWithCovarianceStamped")
        self.ros.on_message(self.t["wheel_odom"], lambda m: setattr(self, "_odom", m))
        await self.ros.subscribe(self.t["wheel_odom"], "nav_msgs/msg/Odometry", throttle_ms=100)

    # ── 狀態 ──
    def current_pose(self) -> Pose | None:
        p = self.be._pose()
        return Pose(x=p["x"], y=p["y"], yaw_deg=p["yaw"]) if p else None

    def moving(self) -> bool:
        if self._odom is None:
            return True                      # 不知道就當作在動（保守）
        tw = self._odom["twist"]["twist"]
        return abs(tw["linear"]["x"]) > 0.01 or abs(tw["angular"]["z"]) > 0.02

    def goal_active(self) -> bool:
        st = self.ros.latest(self.be.t["nav_status"], max_age_s=1e9)
        return bool(st) and any(s["status"] in (1, 2, 3) for s in st["status_list"])

    async def wait_still(self, timeout: float = 10.0) -> None:
        end = time.monotonic() + timeout
        still_since = None
        while time.monotonic() < end:
            if not self.moving() and not self.goal_active():
                still_since = still_since or time.monotonic()
                if time.monotonic() - still_since >= 1.0:
                    return
            else:
                still_since = None
            await asyncio.sleep(0.1)
        raise RobotError("Robot did not come to a stop (or a goal is still active); not relocalizing.")

    # ── cuVGL ──
    async def trigger_vgl(self, timeout: float | None = None, publish: bool = True) -> VglResult:
        """觸發 cuVGL 並等結果。publish=False 時不再觸發，只等之前那次還在背景找的結果。"""
        timeout = timeout or self.cfg["vgl_timeout_s"]
        t0 = time.monotonic()
        self._vgl.clear()
        self.be.expect_vgl(True)
        if publish:
            await self.ros.publish(self.t["vgl_trigger"], "geometry_msgs/msg/PoseWithCovarianceStamped", {
                "header": {"frame_id": "map", "stamp": {"sec": 0, "nanosec": 0}},
                "pose": {"pose": {"position": {"x": 0.0, "y": 0.0, "z": 0.0},
                                  "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}},
                         "covariance": [0.0] * 36}})
        while time.monotonic() - t0 < timeout and not self._vgl:
            if not publish and self.moving():
                break                         # 等背景結果時車子被開走：不再等
            await asyncio.sleep(0.05)
        if not self._vgl:
            return VglResult(pose=None, cuvslam_xy=None, seconds=None)
        t_vgl, m = self._vgl[0]
        p = m["pose"]["pose"]
        pose = Pose(x=p["position"]["x"], y=p["position"]["y"], yaw_deg=quaternion_to_yaw(p["orientation"]))
        # cuVSLAM 會拿 VGL 的結果當提示自己再定位一次，log 會出現 Successfully localized at {x, y, z}
        xy = None
        end = time.monotonic() + 6.0
        while time.monotonic() < end and xy is None:
            for t, log in list(self._rosout):
                if t >= t0 and log.get("name") == "visual_slam_node":
                    mm = re.search(r"Successfully localized at \{([-\d.]+), ([-\d.]+)", log.get("msg", ""))
                    if mm:
                        xy = (float(mm.group(1)), float(mm.group(2)))
            await asyncio.sleep(0.05)
        return VglResult(pose=pose, cuvslam_xy=xy, seconds=round(t_vgl - t0, 2))

    # ── 套用 ──
    async def apply(self, pose: Pose) -> None:
        msg = {"header": {"frame_id": "map", "stamp": {"sec": 0, "nanosec": 0}},
               "pose": {"pose": {"position": {"x": pose.x, "y": pose.y, "z": 0.0},
                                 "orientation": yaw_to_quaternion(pose.yaw_deg)},
                        "covariance": [0.0] * 36}}
        for _ in range(3):                    # 跟 skill 一樣送三次，避免第一則掉掉
            await self.ros.publish(self.t["initial_pose"], "geometry_msgs/msg/PoseWithCovarianceStamped", msg)
            await asyncio.sleep(0.5)
        self.be.reset_drift_history()         # 這次 map->odom 的跳動是我們自己造成的

    async def verify(self, target: Pose, watch_s: float | None = None) -> tuple[bool, str]:
        watch_s = watch_s if watch_s is not None else self.cfg["verify_watch_s"]
        await asyncio.sleep(1.5)
        poses = []
        end = time.monotonic() + watch_s
        while time.monotonic() < end:
            h = self.be.localization_health()
            if not h["ok"]:
                return False, f"localization unhealthy after apply: {h['why']}"
            p = self.current_pose()
            if p:
                poses.append(p)
            await asyncio.sleep(0.5)
        if not poses:
            return False, "no pose while verifying"
        off = poses[0].dist(target)
        drift = max(p.dist(poses[0]) for p in poses)
        tol = self.cfg["verify_tol_m"]
        ok = off <= tol and drift <= tol
        return ok, f"offset {off:.2f} m, drift {drift:.2f} m over {watch_s:.0f} s (tol {tol} m)"

# ── 規則：沒有 LLM ───────────────────────────────────────────────
@dataclass
class RelocalizationPolicy:
    cfg: dict
    history: deque = field(default_factory=lambda: deque(maxlen=20))   # 自動重新定位的時間

    def budget_left(self) -> bool:
        win = self.cfg["budget_window_s"]
        now = time.monotonic()
        return sum(1 for t in self.history if now - t < win) < self.cfg["max_auto_per_window"]

    def evaluate(self, vgls: list[VglResult], dead_reckoned: Pose | None, wheel_dist_m: float) -> list[Gate]:
        c = self.cfg
        gates: list[Gate] = []
        got = [v for v in vgls if v.pose]
        last = got[-1].pose if got else None

        # 1. 靜止、沒有導航目標：在 orchestration 裡 wait_still 已經保證，這裡記錄
        gates.append(Gate(name="still", passed=True, detail="robot stopped, no active goal"))

        # 2. 連續觸發結果一致
        if len(got) < c["vgl_repeats"]:
            gates.append(Gate(name="vgl_consistent", passed=False,
                              detail=f"only {len(got)}/{c['vgl_repeats']} cuVGL matches"))
        else:
            d = max(a.pose.dist(b.pose) for a in got for b in got)
            y = max(a.pose.dyaw(b.pose) for a in got for b in got)
            gates.append(Gate(name="vgl_consistent", passed=d <= c["repeat_tol_m"] and y <= c["repeat_tol_deg"],
                              detail=f"spread {d:.2f} m / {y:.1f}° (tol {c['repeat_tol_m']} m / {c['repeat_tol_deg']}°)"))

        # 3. cuVGL 與 cuVSLAM 重新定位一致
        pairs = [(v.pose, v.cuvslam_xy) for v in got]
        if not pairs or any(xy is None for _, xy in pairs):
            gates.append(Gate(name="vgl_vs_cuvslam", passed=False, detail="no 'Successfully localized' from cuVSLAM"))
        else:
            d = max(math.hypot(p.x - xy[0], p.y - xy[1]) for p, xy in pairs)
            gates.append(Gate(name="vgl_vs_cuvslam", passed=d <= c["vgl_vs_slam_tol_m"],
                              detail=f"max {d:.2f} m (tol {c['vgl_vs_slam_tol_m']} m)"))

        # 4. 合理範圍：跟「最後一次健康的位置 ＋ 之後輪子推算」比
        if dead_reckoned is None or last is None:
            gates.append(Gate(name="plausible", passed=False, detail="no last healthy pose to compare against"))
        else:
            lim = c["plausible_base_m"] + c["plausible_per_m"] * wheel_dist_m
            ylim = c["plausible_base_deg"] + c["plausible_deg_per_m"] * wheel_dist_m
            d, y = last.dist(dead_reckoned), last.dyaw(dead_reckoned)
            gates.append(Gate(name="plausible", passed=d <= lim and y <= ylim,
                              detail=f"{d:.2f} m / {y:.0f}° from dead-reckoned {dead_reckoned} "
                                     f"(limit {lim:.2f} m / {ylim:.0f}° after {wheel_dist_m:.1f} m of wheel travel)"))

        return gates


# ── orchestration ───────────────────────────────────────────────
async def recover_localization(backend, svc: LocalizationService, policy: RelocalizationPolicy,
                               log=print) -> RelocResult:
    """定位不健康時呼叫。成功回傳 accepted=True，失敗時已把位置還原並停著，等人處理。"""
    if not policy.budget_left():
        raise RobotError("Auto-relocalization budget used up for this hour; a person must relocalize.")
    if svc.goal_active():
        await backend.cancel()
    await svc.wait_still()
    # 從這裡開始由我們處理：之前收到的非預期 cuVGL 結果，會被這次的檢查採用或還原掉
    backend.expect_vgl(True)
    backend.clear_unexpected_vgl()

    dead = backend.dead_reckoned_pose()
    dead_pose = Pose(**dead["pose"]) if dead else None
    wheel_dist = dead["wheel_dist_m"] if dead else 0.0
    cands: dict[str, Pose] = {}
    if dead_pose:
        cands["dead_reckoned"] = dead_pose
    log(f"[reloc] 推算位置（最後健康錨點＋輪子）：{dead_pose}，之後輪子走了 {wheel_dist:.1f} m")

    try:
        return await _recover(backend, svc, policy, log, dead_pose, wheel_dist, cands)
    finally:
        backend.expect_vgl(False)
        # 重新定位期間收到的 cuVGL 結果都已經處理（採用或還原）；之後再來的才算「非預期」
        backend.clear_unexpected_vgl()


async def _recover(backend, svc, policy, log, dead_pose, wheel_dist, cands) -> RelocResult:
    vgls: list[VglResult] = []
    waited = False
    i = 0
    while sum(1 for v in vgls if v.pose) < policy.cfg["vgl_repeats"]:
        if svc.moving():
            break                                   # 觸發中車子動了：結果不可信
        i += 1
        v = await svc.trigger_vgl()
        if not v.pose and backend.vgl_searching() and not waited:
            # cuVGL 不能被叫停。放棄等待的話，它之後可能在行駛中配對成功、直接移動 SLAM。
            # 所以車子停著，再等它找完一次；等到了就照常檢查。
            waited = True
            wait_s = policy.cfg.get("vgl_search_wait_s", 60)
            log(f"[reloc] cuVGL {policy.cfg['vgl_timeout_s']} s 沒配對到，仍在背景搜尋；車子停著再等最多 {wait_s} s")
            v = await svc.trigger_vgl(timeout=wait_s, publish=False)
        vgls.append(v)
        log(f"[reloc] cuVGL #{i}: {v.pose} cuVSLAM={v.cuvslam_xy} ({v.seconds} s)")
        if v.pose:
            cands[f"vgl_{i}"] = v.pose
        else:
            break
        await asyncio.sleep(1.0)

    last = next((v.pose for v in reversed(vgls) if v.pose), None)
    gates = policy.evaluate(vgls, dead_pose, wheel_dist)
    gates[0] = Gate(name="still", passed=not svc.moving(), detail="robot stayed still during cuVGL"
                    if not svc.moving() else "robot moved during cuVGL")
    for g in gates:
        log(f"[reloc]   {'✅' if g.passed else '❌'} {g.name}: {g.detail}")

    policy.history.append(time.monotonic())
    if all(g.passed for g in gates):
        await svc.apply(last)
        ok, why = await svc.verify(last)
        gates.append(Gate(name="verify_after_apply", passed=ok, detail=why))
        log(f"[reloc]   {'✅' if ok else '❌'} verify_after_apply: {why}")
        if ok:
            return RelocResult(accepted=True, applied=last, candidates=cands, gates=gates,
                               reason=f"applied cuVGL pose {last}")
    # 不通過：cuVGL 已經自動改了位置，主動還原到推算位置，然後交給人
    if dead_pose:
        await svc.apply(dead_pose)
        log(f"[reloc] 檢查未通過，已還原到推算位置 {dead_pose}")
    failed = ", ".join(g.name for g in gates if not g.passed)
    reason = f"checks failed: {failed}; restored dead-reckoned pose, a person must confirm"
    if backend.vgl_searching():
        reason += ("; cuVGL is STILL searching in the background and cannot be stopped: keep the robot "
                   "still (driving is refused until it finishes), or restart Perceptor")
        log("[reloc] ⚠️ cuVGL 仍在背景搜尋，無法叫停。找完之前不准開車；要立刻開車只能重啟 Perceptor。")
    return RelocResult(accepted=False, applied=dead_pose, candidates=cands, gates=gates, reason=reason)

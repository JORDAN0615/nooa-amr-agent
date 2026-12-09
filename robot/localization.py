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


def _stamp(msg: dict | None) -> float | None:
    try:
        st = msg["header"]["stamp"]
        v = st["sec"] + st["nanosec"] * 1e-9
        return v if v > 0 else None
    except (TypeError, KeyError):
        return None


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
    scan: list[dict] = []         # 每一步狀態機的紀錄
    outcome: str = ""             # resolved_no_op | recovered_verified | needs_human_confirm | blocked_slam_down
    overlay_paths: list[str] = [] # wall_match 對照疊圖 PNG（可自動掛進 UI pending_images）


# ── 感測與動作 ──────────────────────────────────────────────────
class LocalizationService:
    """掛在 Ros2Backend 上，共用 rosbridge 連線與 TF 緩衝。"""

    def __init__(self, backend):
        self.be = backend
        self.cfg = backend.cfg["relocalization"]
        self.t = self.cfg["topics"]
        self.ros = backend.ros
        self._vgl: list[tuple[float, dict]] = []
        self._odom: dict | None = None
        self.dropped_vgl: list[dict] = []    # 因為影像是轉動中拍的而不採用的 cuVGL 結果

    async def start(self) -> None:
        # /rosout 的 callback（cuVSLAM 定位事件、規劃器找不到路）backend 連上時就掛了（Ros2Backend.connect）。
        # 以前 vgl_guard 關掉時這裡再掛一次，每則處理兩次：規劃失敗次數算兩倍、導航提早放棄（2026-12-07）
        await self.ros.subscribe("/rosout", "rcl_interfaces/msg/Log", queue_length=100)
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

    def odom_stamp(self) -> float | None:
        """最新 /odom 的 header.stamp（車上的 ROS 時間，跟 cuVGL 影像時間戳同一個時鐘）。"""
        return _stamp(self._odom)

    async def wait_still(self, timeout: float = 10.0, settle_s: float = 1.0) -> float | None:
        """等車子靜止 settle_s 秒、沒有導航目標。回傳「開始靜止」那一刻的車上時間（odom stamp）。"""
        end = time.monotonic() + timeout
        still_since = None
        still_stamp = None
        while time.monotonic() < end:
            if not self.moving() and not self.goal_active():
                if still_since is None:
                    still_since, still_stamp = time.monotonic(), self.odom_stamp()
                if time.monotonic() - still_since >= settle_s:
                    return still_stamp
            else:
                still_since = still_stamp = None
            await asyncio.sleep(0.1)
        raise RobotError("Robot did not come to a stop (or a goal is still active); not relocalizing.")

    # ── cuVGL ──
    async def trigger_vgl(self, timeout: float | None = None, publish: bool = True,
                          accept_after: float | None = None) -> VglResult:
        """觸發 cuVGL 並等結果。publish=False 時不再觸發，只等之前那次還在背景找的結果。
        accept_after（車上時間）：只接受用這之後拍的影像算出的結果。cuVGL 的 pose stamp 就是影像時間，
        所以轉動中拍的影像算出的配對，即使在停下之後才送到，也會被丟掉。"""
        timeout = timeout or self.cfg["vgl_timeout_s"]
        t0 = time.monotonic()
        self._vgl.clear()
        self.be.expect_vgl(True)
        if publish:
            # cuVSLAM 一次只處理一個提示、沒有逾時；還在處理上一個時再觸發，新提示只會排隊
            stuck = self.be.cuvslam_stuck()
            if stuck or not await self.be.wait_cuvslam_idle(self.cfg.get("cuvslam_stuck_s", 30)):
                raise RobotError(f"Not triggering cuVGL: {stuck or 'cuVSLAM is still localizing'}.")
            await self.ros.publish(self.t["vgl_trigger"], "geometry_msgs/msg/PoseWithCovarianceStamped", {
                "header": {"frame_id": "map", "stamp": {"sec": 0, "nanosec": 0}},
                "pose": {"pose": {"position": {"x": 0.0, "y": 0.0, "z": 0.0},
                                  "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}},
                         "covariance": [0.0] * 36}})

        def usable():
            """丟掉轉動中拍的影像算出的結果，回傳第一個可用的。"""
            keep = []
            for item in self._vgl:
                st = _stamp(item[1])
                if accept_after is not None and st is not None and st < accept_after:
                    self.dropped_vgl.append(item[1])
                else:
                    keep.append(item)
            self._vgl[:] = keep
            return keep[0] if keep else None

        hit = None
        while time.monotonic() - t0 < timeout and hit is None:
            if not publish and self.moving():
                break                         # 等背景結果時車子被開走：不再等
            hit = usable()
            if hit is None:
                await asyncio.sleep(0.05)
        if hit is None:
            return VglResult(pose=None, cuvslam_xy=None, seconds=None)
        t_vgl, m = hit
        p = m["pose"]["pose"]
        pose = Pose(x=p["position"]["x"], y=p["position"]["y"], yaw_deg=quaternion_to_yaw(p["orientation"]))
        # cuVSLAM 會拿 VGL 的結果當提示自己再定位一次：Trying to localize ... around [x, y] → Successfully
        # localized at {x, y} 或 Failed。一般 0.5–2 s，最慢見過 14.5 s，所以等到有結果為止（上限 cuvslam_confirm_timeout_s）。
        xy = None
        end = time.monotonic() + self.cfg.get("cuvslam_confirm_timeout_s", 20)
        while time.monotonic() < end:
            ev = self.be.cuvslam_result_for((pose.x, pose.y), t_vgl)
            if ev is not None and ev["end"] is not None:
                xy = ev["xy"] if ev["ok"] else None
                break
            if ev is None and self.be.cuvslam_stuck():
                break                          # 它卡在別的提示上，不會處理這個
            await asyncio.sleep(0.05)
        return VglResult(pose=pose, cuvslam_xy=xy, seconds=round(t_vgl - t0, 2))

    # ── 套用 ──
    async def apply(self, pose: Pose) -> None:
        """送 /initialpose（guard 會直接套用並呼叫 set_slam_pose）。
        cuVSLAM 正在定位時絕不送：set_slam_pose 打斷它，它可能永遠卡住（2026-11-26 16:38）。"""
        if not await self.be.wait_cuvslam_idle(self.cfg.get("cuvslam_stuck_s", 30)):
            raise RobotError("Not applying a pose: cuVSLAM is still localizing and interrupting it can hang it. "
                             f"{self.be.cuvslam_stuck() or ''}")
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
            if not h["ok"] or h.get("wheel_only"):        # 只靠輪子不算：套用後 guard 要真的收 SLAM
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

        # 3. cuVGL 與 cuVSLAM 重新定位一致：至少一次確認，而且確認過的都一致（沒對上的那次不算反對）
        pairs = [(v.pose, v.cuvslam_xy) for v in got if v.cuvslam_xy is not None]
        if not pairs:
            gates.append(Gate(name="vgl_vs_cuvslam", passed=False, detail="no 'Successfully localized' from cuVSLAM"))
        else:
            d = max(math.hypot(p.x - xy[0], p.y - xy[1]) for p, xy in pairs)
            gates.append(Gate(name="vgl_vs_cuvslam", passed=d <= c["vgl_vs_slam_tol_m"],
                              detail=f"max {d:.2f} m over {len(pairs)}/{len(got)} confirmed "
                                     f"(tol {c['vgl_vs_slam_tol_m']} m)"))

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
                               log=print, scan=None, shadow=None) -> RelocResult:
    """定位不健康時呼叫。成功回傳 accepted=True，失敗時已把位置還原並停著，等人處理。
    scan：擺頭策略（robot.scan.FixedScan / VlmScan）；None 表示不擺頭。
    shadow：只記錄「模型會怎麼選」的策略，不影響動作（用來比較固定順序和模型）。"""
    if not policy.budget_left():
        raise RobotError("Auto-relocalization budget used up for this hour; a person must relocalize.")
    stuck = backend.cuvslam_stuck()
    if stuck:
        raise RobotError(f"Cannot relocalize: {stuck}.")
    if svc.goal_active():
        await backend.cancel()
    still = await svc.wait_still()
    # 從這裡開始由我們處理：之前收到的非預期 cuVGL 結果，會被這次的檢查採用或還原掉
    backend.expect_vgl(True)
    backend.clear_unexpected_vgl()
    svc.dropped_vgl.clear()
    backend.freeze_anchors = True
    try:
        return await _recover(backend, svc, policy, log, still, scan, shadow)
    finally:
        backend.freeze_anchors = False
        backend.expect_vgl(False)
        # 重新定位期間收到的 cuVGL 結果都已經處理（採用或還原）；之後再來的才算「非預期」
        backend.clear_unexpected_vgl()


def _dead(backend, cands, log, when=""):
    dead = backend.dead_reckoned_pose()
    dead_pose = Pose(**dead["pose"]) if dead else None
    wheel_dist = dead["wheel_dist_m"] if dead else 0.0
    if dead_pose:
        cands["dead_reckoned"] = dead_pose
    log(f"[reloc] 推算位置{when}（最後健康錨點＋輪子）：{dead_pose}，之後輪子走了 {wheel_dist:.1f} m")
    return dead_pose, wheel_dist


async def _vgl_pair(svc, policy, log, cands, still, label, timeout=None, first=None):
    """在同一個朝向取得 vgl_repeats 次結果（一致性檢查要用）。first：已經拿到的第一次。"""
    vgls = [first] if first else []
    n = len(vgls)
    while sum(1 for v in vgls if v.pose) < policy.cfg["vgl_repeats"]:
        if svc.moving():
            break                                   # 觸發中車子動了：結果不可信
        if vgls:
            await asyncio.sleep(1.0)
        n += 1
        v = await svc.trigger_vgl(timeout=timeout, accept_after=still)
        vgls.append(v)
        log(f"[reloc] cuVGL {label}#{n}: {v.pose} cuVSLAM={v.cuvslam_xy} ({v.seconds} s)")
        if v.pose:
            cands[f"vgl_{label}{n}"] = v.pose
        else:
            break
    return vgls


async def _recover(backend, svc, policy, log, still, scan, shadow) -> RelocResult:
    cands: dict[str, Pose] = {}
    dead_pose, wheel_dist = _dead(backend, cands, log)
    steps: list[dict] = []

    # 1. 原地朝向
    first = None
    v = await svc.trigger_vgl(accept_after=still)
    log(f"[reloc] cuVGL #1: {v.pose} cuVSLAM={v.cuvslam_xy} ({v.seconds} s)")
    if v.pose:
        cands["vgl_1"] = v.pose
        first = v
    elif backend.vgl_searching() and scan is None:
        # cuVGL 不能被叫停。沒有擺頭可用時，車子停著再等它找完一次；等到了就照常檢查。
        wait_s = policy.cfg.get("vgl_search_wait_s", 60)
        log(f"[reloc] cuVGL {policy.cfg['vgl_timeout_s']} s 沒配對到，仍在背景搜尋；車子停著再等最多 {wait_s} s")
        v = await svc.trigger_vgl(timeout=wait_s, publish=False, accept_after=still)
        log(f"[reloc] cuVGL #1（背景）: {v.pose} cuVSLAM={v.cuvslam_xy} ({v.seconds} s)")
        if v.pose:
            cands["vgl_1"] = v.pose
            first = v
    vgls = await _vgl_pair(svc, policy, log, cands, still, "", first=first) if first else [v]

    # 2. 配對不到：擺頭
    if not any(x.pose for x in vgls) and scan is not None and not svc.moving():
        vgls, steps = await scan_for_match(backend, svc, policy, log, cands, scan, shadow)
        dead_pose, wheel_dist = _dead(backend, cands, log, "（擺頭後）")

    # 3. 檢查
    last = next((x.pose for x in reversed(vgls) if x.pose), None)
    gates = policy.evaluate(vgls, dead_pose, wheel_dist)
    gates[0] = Gate(name="still", passed=not svc.moving(), detail="robot stayed still during cuVGL"
                    if not svc.moving() else "robot moved during cuVGL")
    if svc.dropped_vgl:
        log(f"[reloc] 丟掉 {len(svc.dropped_vgl)} 個用轉動中影像算出的 cuVGL 結果")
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
                               reason=f"applied cuVGL pose {last}", scan=steps)
    # 不通過：cuVGL 可能已經自動改了位置，主動還原到推算位置，然後交給人
    failed = ", ".join(g.name for g in gates if not g.passed)
    reason = f"checks failed: {failed}; restored dead-reckoned pose, a person must confirm"
    if dead_pose:
        try:
            await svc.apply(dead_pose)
            log(f"[reloc] 檢查未通過，已還原到推算位置 {dead_pose}")
        except RobotError as e:
            reason = f"checks failed: {failed}; could NOT restore the dead-reckoned pose ({e}), a person must confirm"
            log(f"[reloc] ⚠️ 沒有還原：{e}")
    if backend.vgl_searching():
        reason += ("; cuVGL is STILL searching in the background and cannot be stopped: keep the robot "
                   "still (driving is refused until it finishes), or restart Perceptor")
        log("[reloc] ⚠️ cuVGL 仍在背景搜尋，無法叫停。找完之前不准開車；要立刻開車只能重啟 Perceptor。")
    return RelocResult(accepted=False, applied=dead_pose, candidates=cands, gates=gates, reason=reason,
                       scan=steps)


# ── 擺頭 ─────────────────────────────────────────────────────────
def _wheel_yaw_deg(backend) -> float | None:
    """輪式里程計的朝向（odom→base_link）。用來量實際轉了多少：/spin 被擋時可能只轉了一半。"""
    try:
        return math.degrees(backend.tf.lookup(backend.tf_cfg["odom_frame"], backend.tf_cfg["base_frame"], 1e9)[2])
    except LookupError:
        return None


async def scan_for_match(backend, svc, policy, log, cands, scan, shadow=None):
    """轉 → 停 → 靜止 → 觸發 cuVGL（只收靜止後的影像），直到配對到或策略喊停。
    回傳 (同一朝向的 cuVGL 結果, 每一步的紀錄)。配對不到時會轉回原本的朝向。"""
    from robot.scan import ScanContext
    sc = policy.cfg["scan"]
    ctx = ScanContext()
    y0 = _wheel_yaw_deg(backend)
    steps: list[dict] = []
    log(f"[scan] 原地朝向配對不到，開始擺頭（策略：{scan.name}）")
    while ctx.turns < sc["max_turns"]:
        step: dict = {"turn": ctx.turns + 1, "from_deg": round(ctx.heading_deg, 1)}
        if shadow is not None:
            try:
                a = await shadow.advise(ctx, backend)
                step["shadow_vlm"] = a.model_dump()
                step["shadow_valid"] = shadow.validate(a, ctx) or "ok"
                step["image"] = str(shadow.last_image)
            except Exception as e:
                step["shadow_vlm"] = f"error: {e!r}"
        choice = await scan.next_turn(ctx, backend)
        if choice is None:
            log("[scan] 策略沒有下一步，停止擺頭")
            break
        if ctx.turned_total_deg + abs(choice.angle_deg) > sc["max_total_deg"]:
            log(f"[scan] 再轉 {choice.angle_deg:+.0f}° 會超過累計上限 {sc['max_total_deg']}°，停止")
            break
        step.update(choice=choice.model_dump())
        if getattr(scan, "last_image", None):
            step["image"] = str(scan.last_image)
        log(f"[scan] 第 {ctx.turns + 1} 次：轉 {choice.angle_deg:+.0f}°（{choice.source}：{choice.reason}）")
        ctx.turns += 1
        target = ctx.heading_deg + choice.angle_deg
        try:
            await backend.spin(choice.angle_deg)
            step["spin"] = "ok"
        except RobotError as e:
            step["spin"] = f"blocked: {e}"
            ctx.blocked_deg.append(target)
            log(f"[scan]   ❌ 轉不過去：{e}")
        still = await svc.wait_still(settle_s=sc["settle_s"])
        y = _wheel_yaw_deg(backend)
        moved = _wrap(y - y0) if (y is not None and y0 is not None) else (target if step["spin"] == "ok" else ctx.heading_deg)
        ctx.turned_total_deg += abs(_wrap(moved - ctx.heading_deg))
        ctx.heading_deg = moved
        step["heading_deg"] = round(moved, 1)
        if step["spin"] != "ok" and any(abs(_wrap(moved - t)) <= 10 for t in ctx.tried_deg):
            steps.append(step)
            continue                                # 被擋、幾乎沒轉：不用再觸發一次
        ctx.tried_deg.append(moved)
        vgls = await _vgl_pair(svc, policy, log, cands, still, f"scan{ctx.turns}_",
                               timeout=sc["vgl_timeout_s"])
        step["vgl"] = [str(v.pose) if v.pose else None for v in vgls]
        steps.append(step)
        if any(v.pose for v in vgls):
            log(f"[scan]   ✅ 在朝向 {moved:+.0f}° 配對到")
            return vgls, steps
    # 配對不到：轉回原本的朝向（盡量，不保證；被擋就算了）
    back = -ctx.heading_deg
    while abs(back) > 5:
        a = max(-sc["max_abs_deg"], min(sc["max_abs_deg"], back))
        try:
            await backend.spin(a)
        except RobotError as e:
            log(f"[scan] 轉回原朝向被擋：{e}")
            break
        back -= a
    await svc.wait_still(settle_s=sc["settle_s"])
    return [VglResult(pose=None, cuvslam_xy=None, seconds=None)], steps


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0

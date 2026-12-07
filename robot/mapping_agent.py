"""建圖 agent：讓 AMR 繞房間一圈，一邊在車上錄 ROS bag，給之後的建圖流程（recordings/run_zed_map_C.sh）用。

為什麼不是「每走一步問一次模型」：一次決策實測 30–170 s，走一圈要幾十步就會慢到不能用，
而且模型估距離、估角度不準。所以分工是：
  System 2  MappingPlanner（NOOA Predict）：看「前鏡頭畫面 + costmap 俯視圖（畫好候選路線 A/B）」，
            決定「繞哪一條、哪個方向」，或改用小步移動、重新看、錄 bag、結束、找人。模型只選代號，不產生座標。
  System 1  MappingSession 的技能（確定性程式，各自帶安全檢查）：
              run_loop  沿牆一圈的 waypoint 由 loop_planner 從 costmap 算出來，逐點送 Nav2（有碰撞檢查）
              move      Nav2 /spin、/drive_on_heading、/backup
              look      重新拍照、重新抓 costmap、重新算路線
              bag       車上 bagctl.py：start / stop / status
  System 0  Nav2 → 馬達
正常情況整圈只問模型一次：選 run_loop 並設 finish_after=true，走完自動停止錄製並結束。
只有出事（waypoint 到不了、錄製不健康、路線算不出來）才把狀況交回模型。

harness（NOOA：模型提出，確定性程式驗證）：
  - validate() 先擋不合格的決定：候選代號不存在、角度/距離不在清單、還沒在錄就移動、錄製不健康、超出預算。
  - 預算：模型呼叫次數、總時間、總行駛距離、總轉角、Nav2 目標數，再加上錄製的時間和大小上限。
  - 錄 bag 一定停得下來：車上 timeout + watchdog（大小、空間、心跳），Mac 端 finally / 訊號 / atexit 都會呼叫 stop。
  - 每次執行寫一行 JSON 到 runs/mapping/<日期>.jsonl。

執行：
  uv run python -m robot.mapping_agent "繞這個會議室一圈建圖" --dry-run   # 真的連車、拍照、問模型，但不動、不錄
  uv run python -m robot.mapping_agent "繞房間一圈" --fake [--scripted]     # 全部在 Mac 上：假 Perceptor + 假 MIC
  uv run python -m robot.mapping_agent "繞會議室一圈建圖" --confirm-on-site # 實車（Jordan 本人在現場才可以）
"""
from __future__ import annotations

import argparse
import asyncio
import atexit
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from robot.backend import RobotError
from robot.paths import project_path
from robot.model_call import model_call
from robot.mapping.bag import BagCtlError, BagRecorder, DryBagCtl, SshBagCtl
from robot.mapping.loop_planner import LoopCandidate, plan_loops, render

DEFAULT_CFG = Path(__file__).with_name("mapping.yaml")


# ── 給模型看的狀況，與模型要交出來的決定 ─────────────────────────
class StepRecord(BaseModel):
    step: int
    skill: str
    args: dict
    reason: str
    outcome: str


class MappingObservation(BaseModel):
    task: str = Field(description="What the operator asked for, e.g. 'drive one loop around this meeting room'.")
    situation: str = Field(description="What just happened (start, loop finished, loop interrupted and why, ...).")
    recording: dict = Field(description="Bag recording on the robot: state, elapsed_s, size_gb, rate_mb_s, limits.")
    loop_candidates: list[dict] = Field(description="Loops computed from the costmap, drawn on the top-down image.")
    planner_note: str
    pose: dict | None = Field(description="Robot pose in the map frame (x, y in m, yaw in degrees).")
    history: list[StepRecord]
    steps_left: int
    seconds_left: int
    drive_budget_left_m: float
    turn_budget_left_deg: float
    goals_left: int
    allowed_spin_deg: list[float]
    allowed_drive_m: list[float]


class MappingAction(BaseModel):
    skill: Literal["run_loop", "move", "look", "bag", "finish", "ask_human"]
    candidate: str | None = Field(None, description="run_loop: id of a loop candidate (A, B, ...).")
    direction: Literal["ccw", "cw"] = Field("ccw", description="run_loop: ccw = the numbered order on the image.")
    finish_after: bool = Field(False, description="run_loop: stop recording and finish right after a complete loop.")
    move_kind: Literal["spin", "drive"] | None = Field(None, description="move: spin in place or drive straight.")
    amount: float | None = Field(None, description="move: spin degrees (+ = left) or drive metres (+ = forward), "
                                                   "from the allowed lists.")
    bag_op: Literal["start", "stop", "status"] | None = None
    reason: str = ""


try:
    from nooa import Agent, Image, strategy
    from nooa.strategies import PredictStrategy

    class MappingPlanner(Agent):
        """You are the mapping operator of an indoor robot. To build a navigation map, the robot must drive
        slowly around the area while a ROS bag records its stereo camera; the map is built offline later.
        A good mapping run: one smooth loop along the walls of the room (not too close), passing textured
        static things (furniture, shelves, doors, posters), and ending where it started so the views overlap
        (loop closure). Bad: staring at blank walls or glass from close range, fast spins, people walking in
        front of the camera. Deterministic code computes loop candidates from the obstacle map and drives
        them with Nav2 (which stops before collisions); you choose, you never invent coordinates."""

        @strategy(PredictStrategy())
        async def decide(self, observation: MappingObservation, *images: Image) -> MappingAction:
            """images[0]: top-down obstacle map around the robot (+x right, +y up). White = free, black =
            obstacle or too close to one, grey = unknown, light blue = free space reachable from the robot,
            coloured lines = loop candidates (numbers = ccw order, A0/B0 = first point), green triangle = robot
            (tip = front). images[1] (if present): the robot's front camera now (left of image = robot's left).

            Choose ONE next step:
            - run_loop(candidate, direction, finish_after): drive the whole loop. It starts the recording
              itself if needed. Prefer this; set finish_after=true when the loop covers the area asked for,
              so the whole job needs no further decisions. Prefer the candidate with more clearance unless it
              cuts corners of the room that matter. Check with the camera image and the map that the loop is
              inside the room the operator meant (an 'enclosed: false' loop may leak through a door).
            - look: take a new picture and recompute candidates (e.g. after a move, or the costmap is stale).
            - move(move_kind, amount): small spin or straight drive (allowed lists only, recording must be
              running and healthy). Use only to get a better view when no good candidate exists.
            - bag(bag_op): start / stop / status of the recording.
            - finish: stop recording and end (the job is done or nothing more is useful).
            - ask_human: stop and hand over, when the room is not what was asked, no safe loop exists, or
              things keep failing. Learn from `history`; stay within the budgets."""
            ...

    class LlmDecider:
        def __init__(self, llm):
            self.llm = llm

        async def decide(self, obs: MappingObservation, images: list[Path]) -> MappingAction:
            imgs = [Image.from_file(str(p)) for p in images]
            return await MappingPlanner(llm=self.llm).decide(obs, *imgs)
except ImportError:                                  # 測試環境沒有 nooa 也能跑 System 1
    LlmDecider = None


class AutoDecider:
    """不用模型：選第一個候選、逆時針、走完結束（--scripted 和展示用）。"""

    async def decide(self, obs: MappingObservation, images: list[Path]) -> MappingAction:
        if not obs.history and obs.loop_candidates:
            return MappingAction(skill="run_loop", candidate=obs.loop_candidates[0]["id"], finish_after=True,
                                 reason="scripted: first candidate")
        return MappingAction(skill="ask_human", reason="scripted: nothing more to do")


# ── System 1：技能 ───────────────────────────────────────────────
class MappingResult(BaseModel):
    ok: bool
    reason: str
    bag: dict | None
    decisions: int
    steps: list[StepRecord]


class MappingSession:
    def __init__(self, backend, recorder: BagRecorder, cfg: dict, log=print, dry_run: bool = False):
        self.be = backend
        self.rec = recorder
        self.cfg = cfg
        self.acfg, self.pcfg, self.bcfg = cfg["agent"], cfg["planner"], cfg["bag"]
        self.log = log
        self.dry_run = dry_run
        self.cands: dict[str, LoopCandidate] = {}
        self.plan_info: dict = {}
        self.planner_note = ""
        self.overlay: Path | None = None
        self.camera: Path | None = None
        self.driven = 0.0
        self.turned = 0.0
        self.goals = 0
        self.visited: list[tuple[float, float]] = []
        self.journal: list[dict] = []
        self.last_loop_ok = False
        self.bag_final: dict | None = None
        self.t_end = time.monotonic() + self.acfg["time_budget_s"]
        self._shot = 0

    def note(self, **kw) -> None:
        self.journal.append({"t": round(time.time(), 2), **kw})

    def pose(self) -> dict | None:
        p = self.be._pose()
        return None if p is None else {k: round(v, 2) for k, v in p.items()}

    def seconds_left(self) -> int:
        return int(self.t_end - time.monotonic())

    # ── 看 ──
    async def look(self) -> str:
        """拍前鏡頭、抓 global costmap、算繞圈候選、畫俯視圖。"""
        self._shot += 1
        stamp = time.strftime("%Y%m%d_%H%M%S")
        d = Path(self.acfg["image_dir"])
        try:
            self.camera = await self.be.snapshot(d / f"{stamp}_{self._shot}_camera.jpg")
        except RobotError as e:
            self.camera = None
            self.log(f"[map] 沒拍到前鏡頭：{e}")
        pose = self.be._pose()
        if pose is None:
            raise RobotError(f"Robot pose unknown ({self.be.pose_error()}); cannot plan a loop.")
        cm = await self.be.costmap()
        cands, info = plan_loops(cm, pose, self.pcfg)
        self.cands = {c.id: c for c in cands}
        self.plan_info = info
        self.overlay = render(cm, pose, cands, info, d / f"{stamp}_{self._shot}_map.png", self.visited)
        self.planner_note = info.get("reason") or (
            f"reachable free area {info.get('reach_area_m2')} m2 within {self.pcfg.get('max_radius_m', 8)} m; "
            f"{len(cands)} loop candidate(s)")
        self.note(event="look", candidates=[self.cand_summary(c) for c in cands], note=self.planner_note,
                  overlay=str(self.overlay), camera=str(self.camera) if self.camera else None)
        return self.planner_note

    def cand_summary(self, c: LoopCandidate) -> dict:
        p = self.be._pose()
        s = c.summary(self.pcfg, (p["x"], p["y"]) if p else None)
        s["est_gb"] = round(s["est_minutes"] * 60 * self.bcfg.get("expected_rate_mb_s", 69) / 1000, 1)
        return s

    # ── 錄 bag ──
    def new_bag_name(self) -> str:
        return f"{time.strftime('%Y%m%d')}_{self.bcfg.get('name_prefix', 'ZED_nooa')}_{time.strftime('%H%M%S')}"

    async def bag(self, op: str) -> str:
        if op == "start":
            if self.dry_run:
                return f"dry-run: would start recording {self.new_bag_name()} ({len(self.bcfg['topics'])} topics)"
            name = self.new_bag_name()
            st = await self.rec.start(name)
            self.note(event="bag_start", name=name, status=st)
            return f"recording {name} started"
        if op == "stop":
            if self.dry_run:
                return "dry-run: would stop the recording"
            st = await self.rec.stop("agent asked to stop")
            self.bag_final = st
            self.note(event="bag_stop", status=st)
            return f"recording stopped: {st.get('size_gb')} GB, {st.get('elapsed_s')} s, metadata_ok={st.get('metadata_ok')}"
        st = self.rec.last if self.dry_run else await self.rec.status()
        return f"recording status: {_brief(st)}"

    # ── 繞一圈 ──
    async def run_loop(self, cid: str, direction: str) -> str:
        c = self.cands[cid]
        ov = self.pcfg.get("overlap_waypoints", 1)
        route = c.route(direction, ov)
        p = self.pose()
        length = c.length_m(direction, ov, (p["x"], p["y"]) if p else None)
        self.note(event="run_loop", candidate=cid, direction=direction, route=route, length_m=round(length, 1))
        self.last_loop_ok = False
        if self.dry_run:
            self.last_loop_ok = True
            return (f"dry-run: would start recording and drive {len(route)} waypoints ({length:.1f} m) "
                    f"of loop {cid} {direction}: {route}")
        if not self.rec.active:
            await self.bag("start")
        why = await self.rec.wait_healthy(self.bcfg.get("start_healthy_wait_s", 15))
        if why:
            return f"did not move: recording is not healthy ({why})"
        done, skipped, consecutive = 0, [], 0
        for i, (x, y, yaw) in enumerate(route):
            why = self.rec.health()
            if why:
                return self._loop_msg(f"stopped before waypoint {i}: recording unhealthy ({why})", done, route, skipped)
            if self.seconds_left() <= 0:
                return self._loop_msg(f"time budget used up before waypoint {i}", done, route, skipped)
            if self.goals >= self.acfg["max_goals"]:
                return self._loop_msg(f"goal budget used up before waypoint {i}", done, route, skipped)
            p0 = self.pose()
            if p0 and self.driven + math.dist((p0["x"], p0["y"]), (x, y)) > self.acfg["max_total_drive_m"]:
                return self._loop_msg(f"drive budget would be exceeded at waypoint {i}", done, route, skipped)
            self.goals += 1
            try:
                await self.be.navigate_pose(x, y, yaw)
            except RobotError as e:
                skipped.append(i)
                consecutive += 1
                self.note(event="waypoint_failed", i=i, wp=(x, y, yaw), error=str(e))
                self.log(f"[map] waypoint {i} ({x:.2f}, {y:.2f}) 失敗：{e}")
                if consecutive >= 2 or len(skipped) > self.acfg["max_skipped_waypoints"]:
                    return self._loop_msg(f"interrupted at waypoint {i}: {e}", done, route, skipped)
                continue
            finally:
                p1 = self.pose()
                if p0 and p1:
                    self.driven += math.dist((p0["x"], p0["y"]), (p1["x"], p1["y"]))
                    self.visited.append((p1["x"], p1["y"]))
            consecutive = 0
            done += 1
            self.note(event="waypoint", i=i, wp=(x, y, yaw), pose=self.pose())
            self.log(f"[map] waypoint {i + 1}/{len(route)} 到了（{x:.2f}, {y:.2f}）")
        # 最後一個點（回到起點之後的 overlap）有到，才算繞完一圈
        self.last_loop_ok = bool(route) and (len(route) - 1) not in skipped
        return self._loop_msg("loop complete" if self.last_loop_ok else "loop ended without closing", done, route,
                              skipped)

    def _loop_msg(self, head: str, done: int, route: list, skipped: list) -> str:
        return (f"{head}; reached {done}/{len(route)} waypoints, skipped {skipped}, drove {self.driven:.1f} m in "
                f"total; recording: {_brief(self.rec.last)}")

    # ── 小步移動 ──
    async def move(self, kind: str, amount: float) -> str:
        if self.dry_run:
            return f"dry-run: would {kind} {amount:+g}"
        if kind == "spin":
            await self.be.spin(amount)
            self.turned += abs(amount)
            return f"spun {amount:+.0f} deg"
        lim = self.be.cfg.get("relocalization", {}).get("agent", {}).get("max_shift_m", 0.3)
        left = amount
        while abs(left) > 1e-3:
            why = self.rec.health()
            if why:
                return f"stopped after {amount - left:+.2f} m: recording unhealthy ({why})"
            step = math.copysign(min(lim, abs(left)), left)
            await self.be.shift(step)            # Nav2 會撞就中止 → RobotError
            self.driven += abs(step)
            left -= step
        return f"drove {amount:+.2f} m"

    async def finish(self, why: str) -> str:
        if self.rec.active and not self.dry_run:
            st = await self.rec.stop(f"finished: {why}")
            self.bag_final = st
            self.note(event="bag_stop", status=st)
        return why

    def observation(self, task: str, situation: str, history: list[StepRecord], steps_left: int) -> MappingObservation:
        a = self.acfg
        return MappingObservation(
            task=task, situation=situation, recording=_brief_dict(self.rec.last, self.rec.active),
            loop_candidates=[self.cand_summary(c) for c in self.cands.values()], planner_note=self.planner_note,
            pose=self.pose(), history=history, steps_left=steps_left, seconds_left=self.seconds_left(),
            drive_budget_left_m=round(a["max_total_drive_m"] - self.driven, 1),
            turn_budget_left_deg=round(a["max_total_turn_deg"] - self.turned, 1),
            goals_left=a["max_goals"] - self.goals,
            allowed_spin_deg=a["allowed_spin_deg"], allowed_drive_m=a["allowed_drive_m"])

    def write_log(self, task: str, result: MappingResult | None) -> Path | None:
        """每次執行一行 JSON：runs/mapping/<日期>.jsonl。"""
        try:
            d = project_path(self.acfg.get("log_dir", "runs/mapping"))
            d.mkdir(parents=True, exist_ok=True)
            rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": task, "dry_run": self.dry_run,
                   **(result.model_dump() if result else {"ok": False, "reason": "ended without a result"}),
                   "driven_m": round(self.driven, 2), "turned_deg": round(self.turned, 1), "goals": self.goals,
                   "events": self.journal}
            p = d / f"{time.strftime('%Y%m%d')}.jsonl"
            with open(p, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            return p
        except Exception as e:
            self.log(f"[map] 寫紀錄失敗：{e!r}")
            return None


def _brief(st: dict) -> str:
    keys = ("state", "name", "elapsed_s", "size_gb", "rate_mb_s", "max_s", "max_gb", "stop_reason")
    return ", ".join(f"{k}={st[k]}" for k in keys if st.get(k) is not None) or "idle"


def _brief_dict(st: dict, active: bool) -> dict:
    keys = ("state", "name", "elapsed_s", "size_gb", "rate_mb_s", "max_s", "max_gb", "free_gb", "stop_reason")
    return {"started_by_this_agent": active, **{k: st[k] for k in keys if st.get(k) is not None}}


def validate(a: MappingAction, s: MappingSession) -> str | None:
    ac = s.acfg
    if a.skill == "run_loop":
        if not s.cands:
            return f"there is no loop candidate ({s.planner_note}); use look, move or ask_human"
        if a.candidate not in s.cands:
            return f"unknown candidate {a.candidate!r}; choose one of {list(s.cands)}"
        c = s.cands[a.candidate]
        ov = s.pcfg.get("overlap_waypoints", 1)
        p = s.pose()
        length = c.length_m(a.direction, ov, (p["x"], p["y"]) if p else None)
        n = len(c.route(a.direction, ov))
        if length > ac["max_total_drive_m"] - s.driven:
            return f"loop is {length:.1f} m but only {ac['max_total_drive_m'] - s.driven:.1f} m of drive budget is left"
        if n > ac["max_goals"] - s.goals:
            return f"loop needs {n} goals but only {ac['max_goals'] - s.goals} are left"
        est_s = s.cand_summary(c)["est_minutes"] * 60
        rec_s, rec_gb = s.rec.budget_left()
        if est_s > rec_s:
            return f"loop takes about {est_s:.0f} s but the recording has only {rec_s:.0f} s left"
        if est_s > s.seconds_left():
            return f"loop takes about {est_s:.0f} s but only {s.seconds_left()} s of time budget is left"
        est_gb = est_s * s.bcfg.get("expected_rate_mb_s", 69) / 1000
        if est_gb > rec_gb:
            return f"loop records about {est_gb:.0f} GB but only {rec_gb:.0f} GB are left under the cap"
        if s.rec.active and not s.dry_run and s.rec.health():
            return f"recording is not healthy: {s.rec.health()}"
        return None
    if a.skill == "move":
        if a.move_kind not in ("spin", "drive") or a.amount is None:
            return "move needs move_kind (spin/drive) and amount"
        allowed = ac["allowed_spin_deg"] if a.move_kind == "spin" else ac["allowed_drive_m"]
        if not any(abs(a.amount - v) < 1e-6 for v in allowed):
            return f"{a.move_kind} amount must be one of {allowed}"
        if not s.dry_run:
            why = s.rec.health()
            if why:
                return f"do not move while not recording properly: {why}"
        if a.move_kind == "spin" and s.turned + abs(a.amount) > ac["max_total_turn_deg"]:
            return f"turn budget left is {ac['max_total_turn_deg'] - s.turned:.0f} deg"
        if a.move_kind == "drive" and s.driven + abs(a.amount) > ac["max_total_drive_m"]:
            return f"drive budget left is {ac['max_total_drive_m'] - s.driven:.1f} m"
        return None
    if a.skill == "bag":
        if a.bag_op not in ("start", "stop", "status"):
            return "bag needs bag_op: start, stop or status"
        if a.bag_op == "start" and s.rec.active:
            return f"already recording {s.rec.name}"
        if a.bag_op == "stop" and not s.rec.active and not s.dry_run:
            return "no recording started by this agent is running"
    return None


async def _run(a: MappingAction, s: MappingSession) -> str:
    if a.skill == "run_loop":
        return await s.run_loop(a.candidate, a.direction)
    if a.skill == "move":
        return await s.move(a.move_kind, a.amount)
    if a.skill == "look":
        return await s.look()
    if a.skill == "bag":
        return await s.bag(a.bag_op)
    raise ValueError(a.skill)


def _args(a: MappingAction) -> dict:
    keep = {"run_loop": ("candidate", "direction", "finish_after"), "move": ("move_kind", "amount"),
            "bag": ("bag_op",)}.get(a.skill, ())
    return {k: getattr(a, k) for k in keep}


# ── System 2 迴圈 ────────────────────────────────────────────────
async def run_mapping(backend, recorder: BagRecorder, cfg: dict, decider, task: str, log=print,
                      dry_run: bool = False) -> MappingResult:
    """decider：有 async decide(MappingObservation, images: list[Path]) -> MappingAction 的物件。"""
    s = MappingSession(backend, recorder, cfg, log, dry_run)
    ac = s.acfg
    steps: list[StepRecord] = []
    decisions = 0
    result: MappingResult | None = None

    def done(ok: bool, reason: str) -> MappingResult:
        return MappingResult(ok=ok, reason=reason, bag=s.bag_final, decisions=decisions, steps=steps)

    try:
        # 第 0 步固定：先看一次，不用花模型呼叫
        situation = "start: nothing recorded yet. " + await s.look()
        log(f"[map] {s.planner_note}；俯視圖 {s.overlay}")
        invalid = 0
        for i in range(1, ac["max_steps"] + 1):
            if s.seconds_left() <= 0:
                result = done(False, "time budget used up; handing over to a person")
                return result
            obs = s.observation(task, situation, steps, ac["max_steps"] - i + 1)
            images = [p for p in (s.overlay, s.camera) if p]
            source = "agent"
            try:
                decisions += 1
                t0 = time.monotonic()
                a = await model_call(decider.decide(obs, images), ac["decide_timeout_s"])
                log(f"[map] 模型想了 {time.monotonic() - t0:.0f} s")
            except asyncio.CancelledError:
                raise
            except Exception as e:                       # 模型掛掉：不要自己亂動，交給人
                a = MappingAction(skill="ask_human", reason=f"model unavailable: {e!r}")
                source = "fallback"
            why = validate(a, s)
            if why:
                invalid += 1
                steps.append(StepRecord(step=i, skill=a.skill, args=_args(a), reason=a.reason,
                                        outcome=f"REJECTED before running: {why}"))
                log(f"[map] 第 {i} 步 {a.skill} {_args(a)} 被擋下：{why}")
                situation = f"your last choice was rejected: {why}"
                if invalid >= ac["max_invalid"]:
                    result = done(False, "model kept proposing invalid steps; handing over to a person")
                    return result
                continue
            invalid = 0
            log(f"[map] 第 {i} 步 {a.skill} {_args(a)}（{source}）：{a.reason}")
            if a.skill == "ask_human":
                steps.append(StepRecord(step=i, skill="ask_human", args={}, reason=a.reason, outcome="stopped"))
                await s.finish("handed over")
                result = done(False, f"agent handed over to a person: {a.reason}")
                return result
            if a.skill == "finish":
                await s.finish(a.reason)
                steps.append(StepRecord(step=i, skill="finish", args={}, reason=a.reason, outcome="finished"))
                result = done(True, f"finished: {a.reason}")
                return result
            try:
                outcome = await _run(a, s)
            except RobotError as e:                      # 包含 BagCtlError
                outcome = f"error: {e}"
            steps.append(StepRecord(step=i, skill=a.skill, args=_args(a), reason=f"[{source}] {a.reason}",
                                    outcome=outcome))
            log(f"[map]   → {outcome}")
            situation = outcome
            if a.skill == "run_loop" and a.finish_after and s.last_loop_ok:
                await s.finish("loop complete")
                result = done(True, "loop complete; recording stopped")
                return result
        result = done(False, f"used all {ac['max_steps']} decisions; handing over to a person")
        return result
    finally:
        # 不管怎麼結束（例外、Ctrl-C、模型掛掉）：錄製一定要停，而且要確認停了
        if recorder.active:
            try:
                st = await asyncio.shield(recorder.stop("agent ended"))
                s.bag_final = st
                s.note(event="bag_stop", status=st)
            except Exception as e:
                log(f"!!! 錄製可能還在車上跑：{e!r}；請在 MIC 上執行 python3 ~/nooa_mapping/bagctl.py stop")
                s.note(event="bag_stop_failed", error=repr(e))
        if result is not None and s.bag_final:
            result.bag = s.bag_final
        s.write_log(task, result)


# ── 執行 ────────────────────────────────────────────────────────
def load_cfg(path: str | Path = DEFAULT_CFG) -> dict:
    return yaml.safe_load(Path(path).read_text())


FAKE_ROOM = [  # 7 x 5 m 的會議室，中間一張 2 x 1 m 的桌子，東邊牆上有一個 1 m 的門（開著）
    (-1.2, -2.2, 6.2, -2.0), (-1.2, 3.0, 6.2, 3.2), (-1.2, -2.0, -1.0, 3.0),
    (6.0, -2.0, 6.2, 0.5), (6.0, 1.5, 6.2, 3.0), (1.5, 0.0, 3.5, 1.0)]


async def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="建圖 agent：繞房間一圈並在車上錄 ROS bag")
    p.add_argument("task", nargs="?", default="繞這個房間一圈建圖")
    p.add_argument("--dry-run", action="store_true", help="真的連車、拍照、問模型，但不移動、不錄 bag")
    p.add_argument("--fake", action="store_true", help="全部在本機：假 Perceptor + 假 MIC")
    p.add_argument("--scripted", action="store_true", help="不用模型：選第一條路線、走完結束")
    p.add_argument("--confirm-on-site", action="store_true", help="實車執行：Jordan 本人在現場並同意")
    p.add_argument("--url", help="rosbridge URL（預設讀 perceptor.yaml）")
    p.add_argument("--host", help="MIC 的 ssh 位址（預設讀 mapping.yaml 或 AMR_HOST）")
    p.add_argument("--config", default=str(DEFAULT_CFG))
    p.add_argument("--max-min", type=float, help="錄製時間上限（分鐘）")
    p.add_argument("--max-gb", type=float, help="錄製大小上限（GB）")
    a = p.parse_args(argv)
    if not (a.dry_run or a.fake or a.confirm_on_site):
        print("實車執行會讓 AMR 移動、在車上錄 bag：要 Jordan 本人在現場同意，並加上 --confirm-on-site。\n"
              "只想看它會怎麼做：加 --dry-run；在 Mac 上模擬：加 --fake。")
        return 2
    cfg = load_cfg(a.config)
    if a.max_min:
        cfg["bag"]["max_s"] = int(a.max_min * 60)
    if a.max_gb:
        cfg["bag"]["max_gb"] = a.max_gb

    import os
    from robot.ros2_backend import Ros2Backend

    server = fake_task = None
    url = a.url
    if a.fake:
        from robot.fake_rosbridge import serve
        from robot.mapping.fakecar import FakeCar
        fake, server, fake_task = await serve(9197, drive_speed=1.0)
        fake.obstacles = list(FAKE_ROOM)
        fake.x, fake.y, fake.yaw = 0.0, -1.0, 0.0
        fake.map_to_odom = (0.0, 0.0, 0.0)
        url = "ws://127.0.0.1:9197"
        car = FakeCar(Path("runs/fake_mic") / time.strftime("%Y%m%d_%H%M%S"), cfg["bag"]["topics"],
                      rate_bps=cfg["bag"]["expected_rate_mb_s"] * 1e6 / 1000, fast=False)
        # 假車寫檔速度縮小 1000 倍：上限和速率門檻跟著縮
        cfg["bag"].update(max_gb=cfg["bag"]["max_gb"] / 1000, reserve_gb=0.0, min_gb_left=0.0005,
                          min_rate_mb_s=cfg["bag"]["min_rate_mb_s"] / 1000,
                          expected_rate_mb_s=cfg["bag"]["expected_rate_mb_s"] / 1000)
        ctl = car.ctl()
        print(f"[fake] 假 MIC：{car.root}")
    elif a.dry_run:
        ctl = DryBagCtl()
    else:
        host = a.host or os.environ.get("AMR_HOST") or cfg["mic"]["host"]
        ctl = SshBagCtl(host, cfg["mic"]["remote_dir"], cfg["mic"]["container"])
    rec = BagRecorder(ctl, cfg["bag"])
    atexit.register(rec.stop_sync)

    llm = None
    if a.scripted:
        decider = AutoDecider()
    else:
        if LlmDecider is None:
            print("nooa 沒有安裝，不能用模型；加 --scripted")
            return 2
        from nooa.unifiedllm import get_llm_client
        llm = get_llm_client(cfg.get("llm", "deepseek"))
        decider = LlmDecider(llm)

    me = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, me.cancel)
    try:
        async with Ros2Backend(url=url) as be:
            await asyncio.sleep(0.5)
            await be.start_cuvslam()
            await be.start_nvblox()
            be.cfg["max_goals_per_mission"] = max(be.cfg["max_goals_per_mission"], cfg["agent"]["max_goals"])
            be.new_mission()
            await asyncio.sleep(1.0)
            r = await run_mapping(be, rec, cfg, decider, a.task, dry_run=a.dry_run)
        print(json.dumps({k: v for k, v in r.model_dump().items() if k != "steps"}, ensure_ascii=False, indent=1))
        if r.ok and r.bag and not a.fake and not a.dry_run:
            print(f"建圖（在車上 container 裡）：bash /workspaces/isaac_ros-dev/recordings/run_zed_map_C.sh {r.bag['name']}")
        return 0 if r.ok else 1
    except asyncio.CancelledError:
        print("中斷：已停止錄製（若有）並取消導航目標", file=sys.stderr)
        return 130
    finally:
        if llm is not None:
            await llm.aclose()
        if server is not None:
            fake_task.cancel()
            server.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

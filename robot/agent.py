"""NOOA 機器人 agent：人用一句話下指令，agent 判斷要做什麼，一步一步呼叫技能完成。

    uv run python -m robot.agent "去水壺那邊，再回 home"     # 一句話
    uv run python -m robot.agent                             # 連續對話（記得前面說過的話），輸入空白行結束
    uv run python -m robot.agent --dry-run "去前側走道"       # 只規劃、找物體、算座標，不送任何導航目標
    uv run python -m robot.agent --url ws://127.0.0.1:9090 "..."   # 假 Perceptor

分層（NV 投影片）：
  System 2  OperatorPlanner（NOOA Predict）：每一輪看「指令、目前狀況、做過什麼和結果」，選「一個」技能和參數。
  System 1  RobotSkills 的技能：確定性程式，自帶安全檢查，回傳結構化結果（成功或錯誤訊息）。
              go_to_place / go_to_pose / look_for / go_to_object / where_am_i / relocalize /
              list_people / follow_person / ask_operator / finish
              follow_person：車上的 person_follower（car/nooa_follow）偵測、編號、跟隨；安全規則在車上。
              導航途中定位壞掉 → 技能自己呼叫 agentic_recover（另一個 agent）修好再重試一次；上層不用管。
  System 0  Nav2、馬達。

原則（NOOA：模型提出，確定性程式驗證）：
  - 模型只能從清單選技能和參數；validate() 先檢查（地點存在、座標在範圍內、同一個失敗動作最多重試一次…），
    不合格就退回給模型並說明原因，連續不合格就停。
  - 範圍、每次任務的目標上限、定位健康等安全規則在 Ros2Backend，agent 怎麼呼叫都繞不過去。
  - 模型掛掉或逾時 → 停下來回報，不會自己亂動（沒有「固定流程」可以代替使用者的意圖）。
  - 最後的回報用後端的真實狀態（位置、做過的步驟），不只相信模型說的。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Literal

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")  # 172.17.5.206:8080 不需要金鑰

from pydantic import BaseModel, Field

from nooa import Agent, strategy
from nooa.strategies import PredictStrategy

from robot.backend import RobotError
from robot.localization import LocalizationService, RelocalizationPolicy
from robot.object_nav import go_to_object, make_locator
from robot.recovery_agent import LlmDecider, agentic_recover

AGENT_DEFAULTS = {"max_steps": 8, "decide_timeout_s": 60, "max_invalid": 2, "max_retries_same": 1,
                  "max_recoveries_per_request": 2,
                  "log_dir": "runs/agent", "rules_path": str(Path(__file__).with_name("AGENT.md"))}


def load_rules(path: str) -> tuple[str, str]:
    """讀行為規則（AGENT.md）。每句話都重讀，改了 md 不用重開程式。回傳 (內容, 短雜湊)；雜湊寫進紀錄，
    之後才比得出改規則前後的差別。"""
    text = Path(path).read_text()
    return text, hashlib.sha1(text.encode()).hexdigest()[:8]


# ── 給模型看的狀況，與模型要交出來的決定 ─────────────────────────
class StepRecord(BaseModel):
    step: int
    skill: str
    args: dict
    reason: str
    ok: bool
    result: str                                  # 成功的結果或錯誤訊息（原樣給模型看）
    decide_s: float | None = None                # 這一步模型想了多久（秒）


class PastTurn(BaseModel):
    request: str
    outcome: str
    ended_at: dict | None                        # 那次結束時車子的位置


class Observation(BaseModel):
    request: str = Field(description="What the operator just asked for.")
    places: dict[str, dict] = Field(description="Named places: x, y (m), yaw (deg) and a desc of what is there.")
    robot: dict = Field(description="Where the robot is now (x, y, yaw_deg, nearest named place) and whether "
                                    "localization is healthy.")
    request_start: dict = Field(description="Where the robot was when this request was given (x, y, yaw_deg, "
                                            "place). 'Come back' without a place means here.")
    history: list[StepRecord] = Field(description="Skills already run for this request, with results.")
    earlier_turns: list[PastTurn] = Field(description="Earlier requests in this conversation and how they ended.")
    steps_left: int
    dry_run: bool = Field(description="True: nothing will actually move; moves are only planned and checked.")


Skill = Literal["go_to_place", "go_to_pose", "look_for", "go_to_object", "where_am_i", "relocalize",
                "list_people", "follow_person", "ask_operator", "finish"]
MOVING_SKILLS = ("go_to_place", "go_to_pose", "go_to_object", "relocalize", "follow_person")
STOP_WORDS = ("停", "停止", "停下", "停下來", "別跟了", "不要跟了", "stop", "halt")


class OperatorAction(BaseModel):
    skill: Skill
    place: str | None = Field(None, description="go_to_place: one of the keys of `places`.")
    x: float | None = Field(None, description="go_to_pose: map x in meters.")
    y: float | None = Field(None, description="go_to_pose: map y in meters.")
    yaw_deg: float | None = Field(None, description="go_to_pose: heading in degrees (0 = +x, counter-clockwise).")
    object: str | None = Field(None, description="look_for / go_to_object: short ENGLISH description of a thing, "
                                                  "e.g. 'water bottle on the floor'.")
    person_id: int | None = Field(None, description="follow_person: the person's number from list_people "
                                                     "(the operator says e.g. '1號' / 'person 1').")
    minutes: float | None = Field(None, description="follow_person: how long to follow at most, only if the "
                                                     "operator said so.")
    message: str | None = Field(None, description="ask_operator: the question; finish: a short summary for the "
                                                   "operator (in the operator's language).")
    reason: str = Field(description="One sentence: why this is the right next step.")


class OperatorPlanner(Agent):
    """You are the operator agent of a mobile robot (no arm) in an office. A person gives you requests in
    natural language (often Chinese); you carry them out by choosing skills one at a time. Each skill is
    executed by safe deterministic code that may refuse or fail with an error message; read results and
    errors carefully and adapt. You never control wheels directly."""

    @strategy(PredictStrategy())
    async def next_action(self, rules: str, observation: Observation) -> OperatorAction:
        """Follow `rules` (the operator's playbook, Markdown). Choose the ONE next skill for
        `observation.request`:
        - go_to_place(place): drive to a named place. Match the request to a place only when its desc clearly
          names the same location.
        - go_to_pose(x, y, yaw_deg): drive to map coordinates copied exactly from request_start,
          earlier_turns[i].ended_at, or numbers the operator gave (see `rules`).
        - look_for(object): look with the front camera for a thing (box, bottle, chair...) and report where it
          is, without moving. Use when the operator only asks whether/where something is.
        - go_to_object(object): find a thing in the front camera and drive to stop in front of it, facing it.
          Things are not named places. The camera only sees what is in front of the robot now.
        - where_am_i(): current position and localization health.
        - list_people(): the people the robot sees now, each with a number (1, 2, ...) given by the tracker on
          the robot, distance and direction. Does not move.
        - follow_person(person_id, minutes?): keep following that person until the operator says stop, the
          person is lost, or the time limit. It MOVES the robot. person_id must be a number the operator said
          or one from list_people.
        - relocalize(): fix the robot's localization (the robot may turn in place or move up to 0.5 m to get a
          better camera view; safety checks decide whether a new pose is accepted). Use when the operator asks
          to re-localize / says the robot is lost or its position is wrong, or when robot.localization_ok is
          false and the request needs look_for (driving skills already try this once by themselves).
          If it fails, do not call it again for this request; ask the operator. It MOVES the robot: never use
          it when the operator said not to move (e.g. "不要動", "don't move"); ask the operator instead.
        - ask_operator(message): ask the operator when the request is ambiguous, impossible with these skills,
          or something failed in a way you cannot fix. This ends your turn.
        - finish(message): the request is done (or cannot be done); summarise what actually happened.
        Rules: do the request's parts in order. Do not repeat a skill that already failed the same way more
        than once. Never drive to places or poses the operator did not ask for, and never use a skill that moves
        the robot (go_to_*, relocalize, follow_person) when the operator said not to move. If relocalize (or a driving skill's
        automatic re-localization) failed, stop with ask_operator or finish; a person must help."""
        ...


class LlmPlanner:
    def __init__(self, llm):
        self.llm = llm

    async def next_action(self, obs: Observation, rules: str = "") -> OperatorAction:
        return await OperatorPlanner(llm=self.llm).next_action(rules, obs)


# ── System 1：技能 ───────────────────────────────────────────────
class RobotSkills:
    """agent 能用的技能。每個都回傳一段給模型看的結果；拒絕或失敗就丟 RobotError（訊息原樣給模型）。"""

    def __init__(self, backend, llm=None, svc=None, policy=None, locator=None, dry_run=False, log=print,
                 recovery_decider=None):
        self.be, self.llm, self.svc, self.policy, self.log = backend, llm, svc, policy, log
        self.locator = locator or make_locator(backend.cfg, llm)
        self.dry_run = dry_run
        self.decider = recovery_decider or LlmDecider(llm)   # 修復 agent 的 System 2（測試時換成照劇本的）
        # 每句話最多修幾次定位（操作員要求的 + 開車途中自動的）。RobotAgent 每句話開始時歸零。
        # 不用「每小時」額度：有人在下指令，下一句要求再修就該可以修；要防的是同一句話裡無限次呼叫。
        self.recoveries = 0
        self.max_recoveries = AGENT_DEFAULTS["max_recoveries_per_request"]

    def state(self) -> dict:
        loc = self.be.localization()
        h = self.be.localization_health()
        return {"x": loc["x"], "y": loc["y"], "yaw_deg": loc["yaw_deg"], "place": loc["place"],
                "localization_ok": h.get("ok"), "localization": h.get("why")}

    async def _recover(self, problem: str):
        """交給修復 agent（recovery_agent.agentic_recover）。回傳 RelocResult；不能修就丟 RobotError。"""
        if self.svc is None or self.policy is None:
            raise RobotError("Automatic re-localization is not available in this run "
                             "(dry-run, or relocalization is disabled in perceptor.yaml).")
        if self.recoveries >= self.max_recoveries:
            raise RobotError(f"Already tried re-localization {self.recoveries} times for this request; "
                             "a person must check the robot (they can ask again in a new request).")
        self.recoveries += 1
        self.log(f"[agent] 交給修復 agent（第 {self.recoveries} 次，{problem}）")
        r = await agentic_recover(self.be, self.svc, self.policy, self.decider, log=self.log, problem=problem,
                                  use_hourly_budget=False)
        self.log(("[agent] ✅ 已重新定位：" if r.accepted else "[agent] ❌ 重新定位失敗：") + r.reason)
        return r

    async def _relocalize(self) -> bool:
        """開車途中定位不健康：修一次。成功回 True；失敗時修復 agent 已還原並停著。"""
        try:
            return (await self._recover(self.be.localization_health().get("why", ""))).accepted
        except RobotError as e:
            self.log(f"[agent] 無法自動重新定位：{e}")
            return False

    async def relocalize(self) -> str:
        """操作員要求、或 agent 判斷需要時重新定位。成功回傳新位置；失敗丟 RobotError（附試過什麼、候選位置）。"""
        h = self.be.localization_health()
        if self.dry_run:
            return (f"[dry-run] would re-localize (localization now: {h.get('why')}); "
                    "the robot may turn in place or move up to 0.5 m")
        problem = h.get("why", "") if not h.get("ok") else "the operator says the position is wrong"
        r = await self._recover(problem)
        tried = "; ".join(f"{st['skill']} {st.get('args') or ''} → {st['outcome']}" for st in r.scan)
        if not r.accepted:
            cands = {k: str(v) for k, v in r.candidates.items()}
            raise RobotError(f"Re-localization did not succeed: {r.reason}. Tried: {tried}. Candidates: {cands}. "
                             "The robot is stopped; a person must re-localize it.")
        loc = self.be.localization()
        return (f"re-localized at ({loc['x']}, {loc['y']}, {loc['yaw_deg']}°); "
                f"localization now: {self.be.localization_health().get('why')}. Tried: {tried}")

    async def _drive(self, fn, label: str) -> str:
        """導航：定位壞掉就修一次再重試同一個目標；其他錯誤原樣往上丟。"""
        try:
            await fn()
        except RobotError as e:
            if "ocalization" not in str(e) or self.be.localization_health()["ok"]:
                raise
            if not await self._relocalize():
                raise RobotError(f"{e} Automatic re-localization did not succeed; a person must re-localize "
                                 "the robot before it can drive again.") from e
            await fn()
            return f"arrived at {label} (after automatic re-localization)"
        return f"arrived at {label}"

    async def go_to_place(self, place: str) -> str:
        p = self.be.places[place]
        if self.dry_run:
            await self.be.wait_localization_settled()
            return f"[dry-run] would drive to {place} ({p['x']}, {p['y']}, {p['yaw']}°)"
        return await self._drive(lambda: self.be.navigate(place), place)

    async def go_to_pose(self, x: float, y: float, yaw_deg: float) -> str:
        b = self.be.cfg["bounds"]
        if not (b["x_min"] <= x <= b["x_max"] and b["y_min"] <= y <= b["y_max"]):
            raise RobotError(f"Pose ({x}, {y}) is outside the allowed area {b}.")
        if self.dry_run:
            await self.be.wait_localization_settled()
            return f"[dry-run] would drive to ({x:.2f}, {y:.2f}, {yaw_deg:.0f}°)"
        return await self._drive(lambda: self.be.navigate_pose(x, y, yaw_deg), f"({x:.2f}, {y:.2f})")

    async def look_for(self, obj: str) -> str:
        fix = await go_to_object(self.be, self.locator, obj, go=False, log=self.log)
        s = fix.summary()
        return (f"found '{obj}' {math.hypot(*fix.object_base[:2]):.2f} m away ({fix.object_base[0]:.2f} m ahead, "
                f"{fix.object_base[1]:+.2f} m left), {fix.object_base[2]:.2f} m above the floor, at map "
                f"{tuple(s['object_map'])}; image {fix.image}")

    async def go_to_object(self, obj: str) -> str:
        if self.dry_run:
            fix = await go_to_object(self.be, self.locator, obj, go=False, log=self.log)
            g = fix.goal
            return f"[dry-run] found '{obj}'; would stop at ({g.x:.2f}, {g.y:.2f}, {g.yaw_deg:.0f}°) facing it"
        holder = {}

        async def once():
            holder["fix"] = await go_to_object(self.be, self.locator, obj, go=True, log=self.log)
        r = await self._drive(once, f"'{obj}'")
        g = holder["fix"].goal
        return f"{r}: stopped at ({g.x:.2f}, {g.y:.2f}, {g.yaw_deg:.0f}°) facing it"

    async def where_am_i(self) -> str:
        return json.dumps(self.state(), ensure_ascii=False)

    async def list_people(self) -> str:
        """車上追蹤器現在看到的人（編號是 yolo_ros 給的）。不動。"""
        ps = (await self.be.people())["people"]
        if not ps:
            return "no people in view now"
        return "people in view: " + "; ".join(
            f"person {p['id']}: {p['dist_m']:.1f} m away, {_side(p['bearing_deg'])}, at map ({p['x']}, {p['y']})"
            for p in ps)

    async def follow_person(self, person_id: int, minutes: float | None = None) -> str:
        """一直跟著 person_id，直到操作員說停（RobotAgent 取消這個技能）、跟丟或時間到。"""
        if self.dry_run:
            ps = {p["id"]: p for p in (await self.be.people())["people"]}
            if person_id not in ps:
                raise RobotError(f"person {person_id} is not in view now (in view: {sorted(ps) or 'nobody'})")
            return f"[dry-run] would follow person {person_id} (now {ps[person_id]['dist_m']:.1f} m away)"
        cap = self.be.cfg["follow"]["max_minutes"]
        max_s = min(minutes or cap, cap) * 60
        seen = {"state": None}

        def on_status(st: dict) -> None:
            if st["state"] != seen["state"]:
                seen["state"] = st["state"]
                d = st.get("dist_m")
                self.log(f"[follow] {st['state']}" + (f"（離 {person_id} 號 {d} m）" if d is not None else "")
                         + (f"：{st['reason']}" if st.get("reason") else ""))
        st = await self.be.follow_person(person_id, max_s, on_status=on_status)
        text = (f"followed person {person_id} for {st['elapsed_s']:.0f} s; ended: {st['state']} "
                f"({st['reason']})")
        if st["state"] in ("stopped", "lost", "timeout"):  # 正常的結束方式
            return text
        raise RobotError(text)


def _side(bearing_deg: float) -> str:
    b = bearing_deg
    if abs(b) <= 15:
        return "straight ahead"
    return f"{abs(b):.0f}° to the {'left' if b > 0 else 'right'}"


# ── System 2 迴圈 ────────────────────────────────────────────────
def _args(a: OperatorAction) -> dict:
    return {k: v for k, v in a.model_dump(exclude={"skill", "reason"}).items() if v is not None}


def _numbers(text: str) -> list[float]:
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]


def pose_source(a: OperatorAction, request: str, known: dict[str, dict]) -> str | None:
    """go_to_pose 的座標是從哪來的？要嘛是記錄過的位置（相差 5 cm 內），要嘛是操作員親口說的數字。
    都不是就回傳 None：模型自己編的或抄錯的座標不准開過去。"""
    for name, p in known.items():
        if p and p.get("x") is not None and math.dist((a.x, a.y), (p["x"], p["y"])) <= 0.05:
            return name
    nums = _numbers(request)
    if any(abs(a.x - n) < 1e-6 for n in nums) and any(abs(a.y - n) < 1e-6 for n in nums):
        return "operator's numbers"
    return None


def validate(a: OperatorAction, skills: RobotSkills, history: list[StepRecord], max_retries_same: int,
             request: str = "", known: dict[str, dict] | None = None) -> str | None:
    """模型的決定能不能執行？不能就回傳原因（原樣告訴模型）。"""
    be = skills.be
    if a.skill == "go_to_place":
        if a.place not in be.places:
            return f"unknown place {a.place!r}; known places: {list(be.places)}"
    elif a.skill == "go_to_pose":
        if None in (a.x, a.y):
            return "go_to_pose needs x and y"
        b = be.cfg["bounds"]
        if not (b["x_min"] <= a.x <= b["x_max"] and b["y_min"] <= a.y <= b["y_max"]):
            return f"({a.x}, {a.y}) is outside the allowed area {b}"
        if known is not None and pose_source(a, request, known) is None:
            return (f"({a.x}, {a.y}) is not a recorded position (request_start, earlier_turns[i].ended_at) "
                    "and not numbers the operator gave; copy the coordinates exactly")
    elif a.skill in ("look_for", "go_to_object"):
        if not a.object or not a.object.strip():
            return f"{a.skill} needs `object`"
    elif a.skill in ("ask_operator", "finish"):
        if not a.message:
            return f"{a.skill} needs `message`"
    elif a.skill == "follow_person":
        if a.person_id is None:
            return "follow_person needs person_id (a number from list_people or one the operator said)"
        cap = be.cfg.get("follow", {}).get("max_minutes", 5)
        if a.minutes is not None and not (0 < a.minutes <= cap):
            return f"minutes must be between 0 and {cap}"
    elif a.skill == "relocalize":
        if any(h.skill == "relocalize" and not h.ok and not h.result.startswith("REJECTED") for h in history):
            return "relocalize already failed for this request; a person must help (use ask_operator)"
        if any(h.skill == "relocalize" and h.ok for h in history) and skills.be.localization_health().get("ok"):
            return "localization was already fixed and is healthy now"
        if skills.recoveries >= skills.max_recoveries:
            return (f"re-localization was already tried {skills.recoveries} times for this request; "
                    "ask the operator")
    same = [h for h in history if h.skill == a.skill and h.args == _args(a) and not h.ok]
    if len(same) > max_retries_same:
        return f"{a.skill} {_args(a)} already failed {len(same)} times; do something else or stop"
    return None


async def _run(a: OperatorAction, s: RobotSkills) -> str:
    if a.skill == "go_to_place":
        return await s.go_to_place(a.place)
    if a.skill == "go_to_pose":
        return await s.go_to_pose(a.x, a.y, a.yaw_deg or 0.0)
    if a.skill == "look_for":
        return await s.look_for(a.object)
    if a.skill == "go_to_object":
        return await s.go_to_object(a.object)
    if a.skill == "where_am_i":
        return await s.where_am_i()
    if a.skill == "relocalize":
        return await s.relocalize()
    if a.skill == "list_people":
        return await s.list_people()
    if a.skill == "follow_person":
        return await s.follow_person(a.person_id, a.minutes)
    raise ValueError(a.skill)


class TurnResult(BaseModel):
    request: str
    status: Literal["done", "asked", "stopped"]  # done = finish；asked = 問操作員；stopped = 上限或模型失敗
    message: str                                 # 給人看的話（模型寫的 finish / 問題，或程式寫的停止原因）
    steps: list[StepRecord]
    final: dict                                  # 後端實際狀態（不是模型說的）
    seconds: float


class RobotAgent:
    """一個對話：每次 handle() 處理一句話；earlier_turns 讓 agent 記得前面說過的事。"""

    def __init__(self, skills: RobotSkills, planner, cfg: dict | None = None, log=print):
        self.s, self.planner, self.log = skills, planner, log
        self.cfg = {**AGENT_DEFAULTS, **(cfg or {})}
        self.turns: list[PastTurn] = []
        self._stop = asyncio.Event()

    def request_stop(self) -> None:
        """操作員說「停」：中斷正在跑的技能（Nav2 目標取消、跟隨停止），這句話就結束。"""
        self._stop.set()

    async def _run_stoppable(self, a: OperatorAction) -> str | None:
        """跑一個技能；操作員說停就取消它並回傳 None。這句話本身被取消（Ctrl-C）時也一定取消技能。"""
        run = asyncio.ensure_future(_run(a, self.s))
        stop = asyncio.ensure_future(self._stop.wait())
        try:
            await asyncio.wait({run, stop}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            run.cancel()
            stop.cancel()
            await asyncio.gather(run, return_exceptions=True)
            raise
        if run.done():
            stop.cancel()
            return run.result()                           # RobotError 照樣往上丟
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        return None

    async def handle(self, request: str) -> TurnResult:
        t0 = time.monotonic()
        c = self.cfg
        self.s.be.new_mission()                          # 每句話重新計算目標上限
        self.s.recoveries, self.s.max_recoveries = 0, c["max_recoveries_per_request"]   # 修定位的次數也是每句話
        rules, self.rules_hash = load_rules(c["rules_path"])
        st = self.s.state()                              # 這句話開始時的位置：由程式記，不靠模型
        start = {k: st[k] for k in ("x", "y", "yaw_deg", "place")}
        known = {"request_start": start, **{f"earlier_turns[{i}].ended_at": t.ended_at
                                            for i, t in enumerate(self.turns)}}
        steps: list[StepRecord] = []
        self._stop.clear()
        invalid = 0
        status, message = "stopped", f"used all {c['max_steps']} steps without finishing"
        for i in range(1, c["max_steps"] + 1):
            obs = Observation(request=request, robot=self.s.state(), request_start=start, history=steps,
                              earlier_turns=self.turns,
                              places={k: {kk: v[kk] for kk in ("x", "y", "yaw", "desc") if kk in v}
                                      for k, v in self.s.be.places.items()},
                              steps_left=c["max_steps"] - i + 1, dry_run=self.s.dry_run)
            td = time.monotonic()
            try:
                a = await asyncio.wait_for(self.planner.next_action(obs, rules), c["decide_timeout_s"])
            except Exception as e:                       # 模型掛掉：停下來，不猜使用者的意思
                status, message = "stopped", (
                    f"the planner model did not decide within {c['decide_timeout_s']} s; nothing more was done. "
                    "Try saying it more specifically." if isinstance(e, asyncio.TimeoutError)
                    else f"the planner model failed ({e!r}); nothing more was done")
                self.log(f"[agent] 模型無法決定（{time.monotonic() - td:.0f} s）：{e!r}")
                break
            dsec = round(time.monotonic() - td, 1)
            why = validate(a, self.s, steps, c["max_retries_same"], request, known)
            if why:
                invalid += 1
                steps.append(StepRecord(step=i, skill=a.skill, args=_args(a), reason=a.reason, ok=False,
                                        result=f"REJECTED before running: {why}", decide_s=dsec))
                self.log(f"[agent] 第 {i} 步 {a.skill} {_args(a)} 被擋下：{why}")
                if invalid >= c["max_invalid"]:
                    status, message = "stopped", f"the planner kept proposing invalid steps (last: {why})"
                    break
                continue
            invalid = 0
            if a.skill in ("finish", "ask_operator"):
                steps.append(StepRecord(step=i, skill=a.skill, args=_args(a), reason=a.reason, ok=True,
                                        result=a.message, decide_s=dsec))
                status, message = ("done" if a.skill == "finish" else "asked"), a.message
                break
            self.log(f"[agent] 第 {i} 步 {a.skill} {_args(a)}（想了 {dsec} s）：{a.reason}")
            try:
                out, ok = await self._run_stoppable(a), True
            except RobotError as e:
                out, ok = f"ERROR: {e}", False
            if out is None:
                steps.append(StepRecord(step=i, skill=a.skill, args=_args(a), reason=a.reason, ok=False,
                                        result="STOPPED by the operator", decide_s=dsec))
                status, message = "stopped", f"已依照指示停止（{a.skill} 已中斷）。"
                self.log(f"[agent]   → 操作員要求停止，{a.skill} 已中斷")
                break
            steps.append(StepRecord(step=i, skill=a.skill, args=_args(a), reason=a.reason, ok=ok, result=out,
                                    decide_s=dsec))
            self.log(f"[agent]   → {out}")
        final = self.s.state()
        self.turns.append(PastTurn(request=request, outcome=f"{status}: {message}",
                                   ended_at={k: final[k] for k in ("x", "y", "yaw_deg", "place")}))
        r = TurnResult(request=request, status=status, message=message, steps=steps, final=final,
                       seconds=round(time.monotonic() - t0, 1))
        self._save(r)
        return r

    def _save(self, r: TurnResult) -> None:
        """每句話一行 JSON（runs/agent/YYYYMMDD.jsonl），事後查 agent 為什麼這樣做。"""
        d = Path(self.cfg["log_dir"])
        d.mkdir(parents=True, exist_ok=True)
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "dry_run": self.s.dry_run,
               "rules": getattr(self, "rules_hash", None), **r.model_dump()}
        with open(d / f"{time.strftime('%Y%m%d')}.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ── 指令列 ──────────────────────────────────────────────────────
def _print(r: TurnResult) -> None:
    icon = {"done": "✅", "asked": "❓", "stopped": "⛔"}[r.status]
    print(f"{icon} {r.message}")
    print(f"   位置：({r.final['x']}, {r.final['y']}, {r.final['yaw_deg']}°) {r.final['place'] or ''}"
          f"｜定位：{r.final['localization']}｜{len(r.steps)} 步、{r.seconds} s")


async def main(requests: list[str], url: str | None, dry_run: bool) -> None:
    from nooa.unifiedllm import get_llm_client
    from robot.ros2_backend import Ros2Backend
    llm = get_llm_client("deepseek")
    try:
        async with Ros2Backend(url=url) as robot:
            await asyncio.sleep(0.3)
            await robot.start_cuvslam()
            await robot.start_nvblox()
            svc = policy = None
            rc = robot.cfg.get("relocalization", {})
            if rc.get("enabled") and not dry_run:
                svc = LocalizationService(robot)
                await svc.start()
                policy = RelocalizationPolicy(rc)
            await asyncio.sleep(1.2)
            agent = RobotAgent(RobotSkills(robot, llm, svc, policy, dry_run=dry_run), LlmPlanner(llm),
                               robot.cfg.get("operator"))
            if requests:
                _print(await agent.handle(" ".join(requests)))
                return
            print("輸入指令（空白行結束；執行中說「停」可以中斷）" + ("；dry-run：車子不會動" if dry_run else ""))
            lines: asyncio.Queue = asyncio.Queue()

            async def reader():                          # 執行中也要能讀到「停」
                while True:
                    try:
                        t = await asyncio.to_thread(input, "> ")
                    except EOFError:
                        await lines.put(None)
                        return
                    await lines.put(t.strip())
            rd = asyncio.create_task(reader())
            quit_ = False
            while not quit_:
                text = await lines.get()
                if not text:
                    break
                turn = asyncio.create_task(agent.handle(text))
                while not turn.done():
                    get = asyncio.create_task(lines.get())
                    done, _ = await asyncio.wait({turn, get}, return_when=asyncio.FIRST_COMPLETED)
                    if get not in done:
                        get.cancel()
                        continue
                    t = get.result()
                    if t is None or t.lower() in STOP_WORDS:
                        quit_ = t is None
                        agent.request_stop()
                        print("[agent] 收到「停」，正在停止…")
                    elif t:
                        print("（還在執行上一句；說「停」可以中斷）")
                _print(turn.result())
            rd.cancel()
    finally:
        await llm.aclose()


if __name__ == "__main__":
    args, url, dry = sys.argv[1:], None, False
    while args and args[0].startswith("--"):
        if args[0] == "--url":
            url, args = args[1], args[2:]
        elif args[0] == "--dry-run":
            dry, args = True, args[1:]
        else:
            sys.exit(f"unknown option {args[0]}")
    asyncio.run(main(args, url, dry))

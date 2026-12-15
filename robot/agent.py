"""NOOA 機器人 agent：人用一句話下指令，agent 判斷要做什麼，一步一步呼叫技能完成。

    uv run python -m robot.agent "去水壺那邊，再回 home"     # 一句話
    uv run python -m robot.agent                             # 連續對話（記得前面說過的話），輸入空白行結束
    uv run python -m robot.agent --dry-run "去前側走道"       # 只規劃、找物體、算座標，不送任何導航目標
    uv run python -m robot.agent --url ws://127.0.0.1:9090 "..."   # 假 Perceptor

分層（NV 投影片）：
  System 2  OperatorPlanner（NOOA Predict）：每一輪看「指令、目前狀況、做過什麼和結果」，選「一個」技能和參數。
  System 1  robot/skills/ 的 skills（每個 = 一個領域的規則＋tools）：確定性程式，自帶安全檢查，回傳結構化結果。
              navigation（go_to_place、go_to_pose）、objects（look_for、go_to_object）、
              vision（look：拍照，照片附在下一步，規劃模型自己看圖回答）、
              localization（where_am_i、relocalize）、people（list_people、follow_person）
              ＋ 對話控制 ask_operator / finish（harness 處理）
              導航途中定位壞掉 → tool 自己呼叫 agentic_recover（另一個 agent）修好再重試一次；上層不用管。
  System 0  Nav2、馬達。

原則（NOOA：模型提出，確定性程式驗證）：
  - 模型只能從清單選 tool 和參數；validate() 先檢查（地點存在、座標在範圍內、同一個失敗動作最多重試一次…），
    不合格就退回給模型並說明原因，連續不合格就停。
  - 範圍、每次任務的目標上限、定位健康等安全規則在 Ros2Backend，agent 怎麼呼叫都繞不過去。
  - 模型掛掉或逾時 → 停下來回報，不會自己亂動（沒有「固定流程」可以代替使用者的意圖）。
  - 最後的回報用後端的真實狀態（位置、做過的步驟），不只相信模型說的。
"""
from __future__ import annotations

import asyncio
import re
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Literal

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")  # 172.17.5.206:8080 不需要金鑰

from pydantic import BaseModel, Field, create_model

from nooa import Agent, Image, strategy
from nooa.strategies import PredictStrategy

from robot.backend import RobotError
from robot.model_call import model_call
from robot.paths import project_path
from robot.localization import LocalizationService, RelocalizationPolicy
from robot.skills import CATALOG, MOVING_TOOLS, RobotSkills, Turn, pose_source, skills_guide  # noqa: F401

AGENT_DEFAULTS = {"max_steps": 8, "decide_timeout_s": 300, "max_invalid": 2, "max_retries_same": 1,
                  "max_recoveries_per_request": 2, "max_earlier_turns": 20,
                  "log_dir": "runs/agent", "rules_path": str(Path(__file__).with_name("AGENT.md"))}


def load_rules(path: str, offline: bool = False) -> tuple[str, str]:
    """給規劃模型的規則 = AGENT.md（跨領域的規則）＋ # Skills（每個 skill 的規則和 tools，從 robot/skills 產生）。
    每句話都重讀，改了 md 不用重開程式。回傳 (內容, 短雜湊)；雜湊寫進紀錄，之後才比得出改規則前後的差別。
    offline=True：車子沒連上，# Skills 只列不用車的 tools（skills_guide）。"""
    text = Path(path).read_text().rstrip() + "\n\n" + skills_guide(offline) + "\n"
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
    known_objects: list[dict] = Field(default_factory=list, description=(
        "Things the robot found and verified before, newest first: id, name, near (closest named place), "
        "last_seen, mobility (fixed / movable), trusted, and why_not when it is not trusted. See the Finding "
        "things rules."))
    robot: dict = Field(description="Where the robot is now (x, y, yaw_deg, nearest named place) and whether "
                                    "localization is healthy.")
    request_start: dict = Field(description="Where the robot was when this request was given (x, y, yaw_deg, "
                                            "place). 'Come back' without a place means here.")
    history: list[StepRecord] = Field(description="Skills already run for this request, with results.")
    earlier_turns: list[PastTurn] = Field(description="Earlier requests in this conversation and how they ended.")
    steps_left: int
    dry_run: bool = Field(description="True: nothing will actually move; moves are only planned and checked.")


# 模型能選的：所有 skill 的 tools（從 robot/skills 收集）＋兩個對話控制（不是 tool，由 harness 處理）
CONTROL = ("ask_operator", "finish")
STOP_WORDS = ("停", "停止", "停下", "停下來", "停下来", "別跟了", "别跟了", "不要跟了", "stop", "halt")


def is_stop(text: str) -> bool:
    """「停」：鍵盤或語音（語音辨識常帶標點、重複，例如「停！停。」）。"""
    t = re.sub(r"[\s。，,.!！?？、]+", "", text.lower())
    return t in STOP_WORDS or (t and set(t) == {"停"})


def _action_model():
    """模型要交出來的決定：選哪個 tool（或 ask_operator / finish）＋參數。欄位從 tools 的參數自動產生，
    同名參數（例如 look_for 和 go_to_object 的 object）共用一個欄位。"""
    fields: dict = {"skill": (Literal[tuple(CATALOG) + CONTROL], Field(
        description="The tool to run (from # Skills in `rules`), or ask_operator / finish."))}
    users: dict[str, list] = {}
    for t in CATALOG.values():
        for prm in t.params:
            users.setdefault(prm.name, []).append((t.name, prm))
    for name, used in users.items():
        typ = used[0][1].type
        desc = " / ".join(n for n, _ in used) + ": " + used[0][1].description
        fields[name] = (typ | None, Field(None, description=desc))
    fields["message"] = (str | None, Field(None, description="ask_operator: the question; finish: a short summary "
                                                             "for the operator (in the operator's language)."))
    fields["reason"] = (str, Field(description="One sentence: why this is the right next step."))
    return create_model("OperatorAction", **fields)


OperatorAction = _action_model()


class OperatorPlanner(Agent):
    """You are the operator agent of a mobile robot (no arm) in an office. A person gives you requests in
    natural language (often Chinese); you carry them out by choosing tools one at a time. Each tool is
    executed by safe deterministic code that may refuse or fail with an error message; read results and
    errors carefully and adapt. You never control wheels directly."""

    @strategy(PredictStrategy())
    async def next_action(self, rules: str, observation: Observation, *images: Image) -> OperatorAction:
        """Follow `rules` (the operator's playbook, Markdown): general rules first, then `# Skills` with each
        skill's usage rules and its tools (arguments, and whether the tool MOVES the robot).
        Choose the ONE next step for `observation.request`: put the tool name in `skill` and fill only that
        tool's arguments. Two more choices end your turn:
        - ask_operator(message): ask the operator when the request is ambiguous, impossible with these tools,
          or something failed in a way you cannot fix.
        - finish(message): the request is done (or cannot be done); summarise what actually happened.
        Rules: do the request's parts in order. Do not repeat a tool that already failed the same way more
        than once. Never drive to places or poses the operator did not ask for, and never use a tool that
        MOVES the robot when the operator said not to move. If relocalize (or a driving tool's automatic
        re-localization) failed, stop with ask_operator or finish; a person must help.
        Attached images: the photo the last step's `look` took (none otherwise): one picture with LEFT | FRONT |
        RIGHT camera panels, or one camera if `look` named it. Look at it yourself and use what you see; it is
        attached only this once."""
        ...


class LlmPlanner:
    def __init__(self, llm):
        self.llm = llm

    async def next_action(self, obs: Observation, rules: str = "", images: list | None = None) -> OperatorAction:
        imgs = [Image.from_file(str(p)) for p in images or []]
        return await OperatorPlanner(llm=self.llm).next_action(rules, obs, *imgs)   # *images：NOOA 只把這種（或單一 Image 參數）附成圖片，list 不會


# ── System 2 迴圈 ────────────────────────────────────────────────
def _args(a) -> dict:
    return {k: v for k, v in a.model_dump(exclude={"skill", "reason"}).items() if v is not None}


def validate(a, skills: RobotSkills, history: list[StepRecord], max_retries_same: int,
             request: str = "", known: dict[str, dict] | None = None, earlier: list | None = None) -> str | None:
    """模型的決定能不能執行？不能就回傳原因（原樣告訴模型）。各 tool 自己的檢查在它的 skill（check_<tool>）。"""
    if a.skill in CONTROL:
        if not a.message:
            return f"{a.skill} needs `message`"
    else:
        why = skills.check(a.skill, _args(a), Turn(request=request, history=history, known=known,
                                                   earlier=list(earlier or [])))
        if why:
            return why
    same = [h for h in history if h.skill == a.skill and h.args == _args(a) and not h.ok]
    if len(same) > max_retries_same:
        return f"{a.skill} {_args(a)} already failed {len(same)} times; do something else or stop"
    return None


Status = Literal["done", "asked", "stopped"]


class TurnResult(BaseModel):
    request: str
    status: Status  # done = finish；asked = 問操作員；stopped = 上限或模型失敗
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
        self.on_event = None          # 網頁 UI（frontend/）用：每一步發一個 dict，見 _emit 的呼叫處

    def _emit(self, kind: str, **kw) -> None:
        if self.on_event is not None:
            try:
                self.on_event({"type": kind, "t": time.time(), **kw})
            except Exception:
                pass                  # UI 出錯不能影響 agent

    def request_stop(self) -> None:
        """操作員說「停」：中斷正在跑的技能（Nav2 目標取消、跟隨停止），這句話就結束。"""
        self._stop.set()

    async def _run_stoppable(self, a) -> str | None:
        """跑一個技能；操作員說停就取消它並回傳 None。這句話本身被取消（Ctrl-C）時也一定取消技能。"""
        run = asyncio.ensure_future(self.s.call(a.skill, _args(a)))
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

    async def _decide(self, ask, timeout_s: float):
        """等規劃模型決定下一步（最多 timeout_s 秒，逾時丟 TimeoutError）。操作員說停就不等了：請求也斷掉
        （model_call 負責），回傳 None。不這樣的話，按「停」要等模型想完（最多 timeout_s）才會停。"""
        if self._stop.is_set():                           # 上一步一做完就按了停：不用再問模型
            ask.close()
            return None
        call = asyncio.ensure_future(model_call(ask, timeout_s))
        stop = asyncio.ensure_future(self._stop.wait())
        try:
            await asyncio.wait({call, stop}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            call.cancel()
            stop.cancel()
            await asyncio.gather(call, stop, return_exceptions=True)
            raise
        if call.done():
            stop.cancel()
            return call.result()                          # 逾時、模型錯誤照樣往上丟
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        return None

    async def handle(self, request: str) -> TurnResult:
        t0 = time.monotonic()
        c = self.cfg
        self.s.be.new_mission()                          # 每句話重新計算目標上限
        self.s.recoveries, self.s.max_recoveries = 0, c["max_recoveries_per_request"]   # 修定位的次數也是每句話
        rules, self.rules_hash = load_rules(c["rules_path"], offline=not self.s.connected)
        st = self.s.state()                              # 這句話開始時的位置：由程式記，不靠模型
        start = {k: st[k] for k in ("x", "y", "yaw_deg", "place")}
        known = {"request_start": start, **{f"earlier_turns[{i}].ended_at": t.ended_at
                                            for i, t in enumerate(self.turns)}}
        steps: list[StepRecord] = []
        self._stop.clear()
        invalid = 0
        self.s.take_images()                             # 上一句留下的照片不帶到這一句
        images: list = []
        status, message = "stopped", f"used all {c['max_steps']} steps without finishing"
        self._emit("turn_start", request=request, robot=start)
        for i in range(1, c["max_steps"] + 1):
            self._emit("thinking", step=i)
            obs = Observation(request=request, robot=self.s.state(), request_start=start, history=steps,
                              earlier_turns=self.turns,
                              places={k: {kk: v[kk] for kk in ("x", "y", "yaw", "desc") if kk in v}
                                      for k, v in self.s.be.places.items()},
                              known_objects=self.s.skills["objects"].known_list(),
                              steps_left=c["max_steps"] - i + 1, dry_run=self.s.dry_run)
            td = time.monotonic()
            try:
                ask = self.planner.next_action(obs, rules, images=images) if images else \
                    self.planner.next_action(obs, rules)
                a = await self._decide(ask, c["decide_timeout_s"])     # 逾時或被停：請求真的斷掉，不佔 DeepSeek
            except Exception as e:                       # 模型掛掉：停下來，不猜使用者的意思
                status, message = "stopped", (
                    f"the planner model did not decide within {c['decide_timeout_s']} s; nothing more was done. "
                    "Try saying it more specifically." if isinstance(e, asyncio.TimeoutError)
                    else f"the planner model failed ({e!r}); nothing more was done")
                self.log(f"[agent] 模型無法決定（{time.monotonic() - td:.0f} s）：{e!r}")
                self._emit("error", step=i, message=message)
                break
            dsec = round(time.monotonic() - td, 1)
            if a is None:                                # 模型還在想時操作員說停
                status, message = "stopped", f"已依照指示停止（模型還在決定第 {i} 步，這一步沒有執行）。"
                self.log(f"[agent] 操作員要求停止：模型想了 {dsec} s 還沒決定第 {i} 步，不等了")
                break
            images = []                                  # 照片只附一步
            why = validate(a, self.s, steps, c["max_retries_same"], request, known, self.turns)
            if why:
                invalid += 1
                steps.append(StepRecord(step=i, skill=a.skill, args=_args(a), reason=a.reason, ok=False,
                                        result=f"REJECTED before running: {why}", decide_s=dsec))
                self.log(f"[agent] 第 {i} 步 {a.skill} {_args(a)} 被擋下：{why}")
                self._emit("rejected", step=i, tool=a.skill, args=_args(a), reason=a.reason, why=why, decide_s=dsec)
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
            ended, images = await self._run_step(i, a, dsec, steps)
            if ended is not None:
                status, message = ended
                break
        return self._end_turn(request, status, message, steps, t0)

    async def run_tool(self, request: str, a) -> TurnResult:
        """不問規劃模型，直接跑一個 tool 當成一句話（網頁地圖點選目標 → go_to_pose）。a：OperatorAction。
        跟 handle() 一樣：目標上限、修定位次數重算、執行前檢查、操作員說停會中斷、記進 earlier_turns 和紀錄檔。"""
        t0 = time.monotonic()
        self.s.be.new_mission()
        self.s.recoveries, self.s.max_recoveries = 0, self.cfg["max_recoveries_per_request"]
        self._stop.clear()
        self.s.take_images()
        st = self.s.state()
        self._emit("turn_start", request=request, robot={k: st[k] for k in ("x", "y", "yaw_deg", "place")})
        steps: list[StepRecord] = []
        why = self.s.check(a.skill, _args(a), Turn(request=request))
        if why:
            steps.append(StepRecord(step=1, skill=a.skill, args=_args(a), reason=a.reason, ok=False,
                                    result=f"REJECTED before running: {why}"))
            self._emit("rejected", step=1, tool=a.skill, args=_args(a), reason=a.reason, why=why, decide_s=0.0)
            return self._end_turn(request, "stopped", f"沒有執行：{why}", steps, t0)
        ended, _ = await self._run_step(1, a, 0.0, steps)
        if ended is not None:
            return self._end_turn(request, ended[0], ended[1], steps, t0)
        last = steps[-1]
        return self._end_turn(request, "done" if last.ok else "stopped", last.result, steps, t0)

    async def _run_step(self, i: int, a, dsec: float,
                        steps: list[StepRecord]) -> tuple[tuple[Status, str] | None, list]:
        """跑第 i 步的 tool（已經通過檢查）。回傳 (這句話要不要結束：(status, message) 或 None, look() 拍的照片)。"""
        self.log(f"[agent] 第 {i} 步 {a.skill} {_args(a)}（想了 {dsec} s）：{a.reason}")
        spec = CATALOG.get(a.skill)
        self._emit("tool_start", step=i, tool=a.skill, args=_args(a), reason=a.reason, decide_s=dsec,
                   moving=bool(spec and spec.moving))
        tt = time.monotonic()
        try:
            out, ok = await self._run_stoppable(a), True
        except RobotError as e:
            out, ok = f"ERROR: {e}", False
        except Exception as e:                       # 程式自己的錯（bug），不是車子拒絕：記下來、這句話停下來
            self.log(f"[agent] {a.skill} 程式出錯：{traceback.format_exc()}")
            steps.append(StepRecord(step=i, skill=a.skill, args=_args(a), reason=a.reason, ok=False,
                                    result=f"INTERNAL ERROR (a bug in the robot code): {e!r}", decide_s=dsec))
            # 每個 tool_start 都要有 tool_end：網頁靠它收掉這一步的轉圈和 DINO 畫面（2026-12-10 按停後 DINO 留 10 分鐘）
            self._emit("tool_end", step=i, tool=a.skill, ok=False, result=steps[-1].result,
                       seconds=round(time.monotonic() - tt, 1), images=[])
            message = (f"執行 {a.skill} 時程式出錯（{e!r}），這句話先停下來；"
                       "請把這段訊息給開發的人看。")
            self._emit("error", step=i, message=message)
            return ("stopped", message), []
        if out is None:
            steps.append(StepRecord(step=i, skill=a.skill, args=_args(a), reason=a.reason, ok=False,
                                    result="STOPPED by the operator", decide_s=dsec))
            self._emit("tool_end", step=i, tool=a.skill, ok=False, result="STOPPED by the operator",
                       seconds=round(time.monotonic() - tt, 1), images=[])
            self.log(f"[agent]   → 操作員要求停止，{a.skill} 已中斷")
            return ("stopped", f"已依照指示停止（{a.skill} 已中斷）。"), []
        steps.append(StepRecord(step=i, skill=a.skill, args=_args(a), reason=a.reason, ok=ok, result=out,
                                decide_s=dsec))
        images = self.s.take_images()                # look() 拍的照片：下一步給模型看
        self.log(f"[agent]   → {out}")
        self._emit("tool_end", step=i, tool=a.skill, ok=ok, result=out, seconds=round(time.monotonic() - tt, 1),
                   images=[str(p) for p in images])
        return None, images

    def _end_turn(self, request: str, status: Status, message: str, steps: list[StepRecord], t0: float) -> TurnResult:
        c = self.cfg
        final = self.s.state()
        self.turns.append(PastTurn(request=request, outcome=f"{status}: {message}",
                                   ended_at={k: final[k] for k in ("x", "y", "yaw_deg", "place")}))
        del self.turns[:-max(1, int(c["max_earlier_turns"]))]   # 每一步都整份送給模型：只留最近幾句
        r = TurnResult(request=request, status=status, message=message, steps=steps, final=final,
                       seconds=round(time.monotonic() - t0, 1))
        self._emit("turn_end", status=status, message=message, final=final, seconds=r.seconds, steps=len(steps))
        self._save(r)
        return r

    def _save(self, r: TurnResult) -> None:
        """每句話一行 JSON（runs/agent/YYYYMMDD.jsonl），事後查 agent 為什麼這樣做。"""
        d = project_path(self.cfg["log_dir"])
        d.mkdir(parents=True, exist_ok=True)
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "dry_run": self.s.dry_run, "connected": self.s.connected,
               "rules": getattr(self, "rules_hash", None), **r.model_dump()}
        with open(d / f"{time.strftime('%Y%m%d')}.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ── 指令列 ──────────────────────────────────────────────────────
def _print(r: TurnResult) -> None:
    icon = {"done": "✅", "asked": "❓", "stopped": "⛔"}[r.status]
    print(f"{icon} {r.message}")
    print(f"   位置：({r.final['x']}, {r.final['y']}, {r.final['yaw_deg']}°) {r.final['place'] or ''}"
          f"｜定位：{r.final['localization']}｜{len(r.steps)} 步、{r.seconds} s")


async def main(requests: list[str], url: str | None, dry_run: bool, voice: bool = False) -> None:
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
            if requests and not voice:
                _print(await agent.handle(" ".join(requests)))
                return
            print("輸入指令（空白行結束；執行中說「停」可以中斷）" + ("；dry-run：車子不會動" if dry_run else ""))
            lines: asyncio.Queue = asyncio.Queue()

            def prompt():                                # 「> 」只在等下一句時印（做完一句、印完結果之後）
                print("> ", end="", flush=True)

            async def reader():                          # 執行中也要能讀到「停」；這裡不印提示，不然會插在輸出前面
                while True:
                    try:
                        t = await asyncio.to_thread(input)
                    except EOFError:
                        await lines.put(None)
                        return
                    await lines.put(t.strip())
            rd = asyncio.create_task(reader())
            mic = None
            if voice:                                    # 語音：辨識出的每一句放進同一個 queue，跟打字一樣
                from robot.voice import attach
                mic = await asyncio.to_thread(attach, asyncio.get_running_loop(), lines, robot.cfg.get("voice"))
                print("用講的也可以：講完停一下就會送出；說「停」可以中斷")
            quit_ = False
            prompt()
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
                    if t is None or is_stop(t):
                        quit_ = t is None
                        agent.request_stop()
                        print("[agent] 收到「停」，正在停止…")
                    elif t:
                        print("（還在執行上一句；說「停」可以中斷）")
                _print(turn.result())
                if not quit_:
                    prompt()
            rd.cancel()
            if mic is not None:
                mic.stop()
    finally:
        await llm.aclose()


if __name__ == "__main__":
    args, url, dry, voice = sys.argv[1:], None, False, False
    while args and args[0].startswith("--"):
        if args[0] == "--url":
            url, args = args[1], args[2:]
        elif args[0] == "--voice":
            voice, args = True, args[1:]
        elif args[0] == "--dry-run":
            dry, args = True, args[1:]
        else:
            sys.exit(f"unknown option {args[0]}")
    asyncio.run(main(args, url, dry, voice))

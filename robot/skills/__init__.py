"""機器人 agent 的 skills（照 NOOA 官方定義：skill = 一個領域的使用規則＋它的 tools）。

    navigation.py    導航        go_to_place、go_to_pose
    objects.py       找東西      look_for、go_to_object
    localization.py  定位        where_am_i、relocalize
    people.py        跟隨人      list_people、follow_person
    vision.py        看畫面      look（照片附在下一步給規劃模型自己看）
    memory.py        記憶        remember_here、recall（拍照＋VLM 描述存進 runs/memory，之後依時間地點撈）、
                                 list_patrol_runs、recall_patrol（列出巡檢趟次；只撈指定的一趟或幾趟來比較）
    patrol.py        巡檢        patrol（固定路線、每站拍四面、存進記憶、回家）
    schedule.py      排程        schedule_task、list_schedules、pause/resume/delete_schedule（觸發在 UI server）

這個檔案把所有 skill 的 tools 收集成一張表（CATALOG：tool 名稱 → 定義），agent 靠名稱呼叫。
加一個 tool：在對應的 skill 類別裡加一個 @tool 方法（見 base.py）；加一個 skill：新檔案＋加進 SKILLS。

這裡的程式只是給 agent 用的外殼；真正做事的在 ros2_backend.py、object_nav.py、parking.py、
follow_core.py、recovery_agent.py，沒有因為拆分而改變。
"""
from __future__ import annotations

import asyncio

from robot.backend import RobotError
from robot.object_nav import make_locator
from robot.recovery_agent import LlmDecider, agentic_recover
from robot.skills.base import RobotSkill, ToolSpec, Turn, tool
from robot.skills.localization import Localization
from robot.skills.memory import Memory
from robot.skills.patrol import Patrol
from robot.skills.navigation import Navigation, pose_source
from robot.skills.objects import Objects
from robot.skills.people import People
from robot.skills.schedule import Schedule
from robot.skills.vision import Vision

SKILLS: list[type[RobotSkill]] = [Navigation, Objects, Vision, Localization, People, Memory, Patrol, Schedule]


def _catalog() -> dict[str, ToolSpec]:
    out: dict[str, ToolSpec] = {}
    for cls in SKILLS:
        for t in cls.tool_specs():
            if t.name in out:
                raise TypeError(f"tool {t.name!r} is defined in both {out[t.name].skill} and {t.skill}")
            out[t.name] = t
    return out


CATALOG = _catalog()
MOVING_TOOLS = tuple(n for n, t in CATALOG.items() if t.moving)


OFFLINE_TOOLS = tuple(n for n, t in CATALOG.items() if t.offline)

OFFLINE_NOTE = ("**The robot is NOT connected right now.** Only the tools below work: they read and write data kept on "
                "this computer (stored records, schedules). Everything else (driving, turning, photos, looking for "
                "objects or people, following, where_am_i, relocalize, remember_here, patrol) is unavailable until "
                "the robot is connected again. If the request needs any of that, use finish to tell the operator "
                "the robot is not connected and nothing was done; do not guess where the robot is or what it sees.")


def skills_guide(offline: bool = False) -> str:
    """給規劃模型看的 # Skills 段落：每個 skill 的規則和 tools（從程式產生，跟實作不會對不上）。
    offline=True（車子沒連上）：開頭說明車子沒連上，只列不用車的 tools，沒有這種 tool 的 skill 整段不列。"""
    if not offline:
        return "# Skills\n\nEach skill has usage rules and tools. Choose tools only from this list.\n\n" + \
            "\n\n".join(cls.guide() for cls in SKILLS)
    return "# Skills\n\n" + OFFLINE_NOTE + "\n\n" + \
        "\n\n".join(cls.guide(offline=True) for cls in SKILLS if any(t.offline for t in cls.tool_specs()))


def needs_robot(name: str) -> str:
    """車子沒連上時叫了要車的 tool：給模型的拒絕原因。"""
    return (f"{name} needs the robot, which is not connected right now; nothing was sent to the robot. "
            f"Tools that work now: {', '.join(OFFLINE_TOOLS)}. Tell the operator the robot is not connected.")


class RobotSkills:
    """agent 的執行環境：後端、模型、dry_run、log，所有 skill 共用的開車與修定位，以及 tool 表。
    每個 tool 回傳一段給模型看的結果；拒絕或失敗就丟 RobotError（訊息原樣給模型）。"""

    def __init__(self, backend, llm=None, svc=None, policy=None, locator=None, dry_run=False, log=print,
                 recovery_decider=None, max_recoveries: int = 2):
        self.be, self.llm, self.svc, self.policy, self.log = backend, llm, svc, policy, log
        self.locator = locator or make_locator(backend.cfg, llm)
        self.dry_run = dry_run
        self.decider = recovery_decider or LlmDecider(llm)   # 修復 agent 的 System 2（測試時換成照劇本的）
        # 每句話最多修幾次定位（操作員要求的 + 開車途中自動的）。RobotAgent 每句話開始時歸零。
        # 不用「每小時」額度：有人在下指令，下一句要求再修就該可以修；要防的是同一句話裡無限次呼叫。
        self.recoveries = 0
        self.pending_images: list = []                     # look() 拍的照片：附在下一步給規劃模型
        self.max_recoveries = max_recoveries
        self.skills: dict[str, RobotSkill] = {cls.name: cls(self) for cls in SKILLS}

    def close(self) -> None:
        """關掉各 skill 開的資料庫連線（以前每次換連線都新開一組、舊的不關）。"""
        for sk in self.skills.values():
            sk.close()

    @property
    def connected(self) -> bool:
        """車子有沒有連上（離線模式的 OfflineBackend 是 False；Ros2Backend 和測試用的假後端沒有這個欄位＝有連上）。"""
        return getattr(self.be, "connected", True)

    # ── tool 表 ──────────────────────────────────────────────────
    def tool(self, name: str):
        """名稱 → 綁好 skill 的 tool 方法。"""
        return getattr(self.skills[CATALOG[name].skill], name)

    def __getattr__(self, name: str):
        # 讓 skills.go_to_place(...)、skills.follow_person(...) 這種寫法照樣能用
        if name in CATALOG and "skills" in self.__dict__:
            return self.tool(name)
        raise AttributeError(name)

    def check(self, name: str, args: dict, turn: Turn) -> str | None:
        """執行前檢查：必填參數、該 skill 的 check_<tool>。不能執行就回傳原因。"""
        spec = CATALOG[name]
        if not self.connected and not spec.offline:
            return needs_robot(name)
        missing = [p.name for p in spec.params if p.required and
                   (args.get(p.name) is None or (isinstance(args[p.name], str) and not args[p.name].strip()))]
        if missing:
            return f"{name} needs {' and '.join(missing)}"
        return self.skills[spec.skill].check(name, args, turn)

    async def call(self, name: str, args: dict) -> str:
        spec = CATALOG[name]
        if not self.connected and not spec.offline:          # check 已經擋了；這裡是保險
            raise RobotError(needs_robot(name))
        return await self.tool(name)(**{p.name: args[p.name] for p in spec.params if args.get(p.name) is not None})

    def take_images(self) -> list:
        """拿走 look() 拍好的照片（只附一次）。"""
        out, self.pending_images = self.pending_images, []
        return out

    # ── 共用 ─────────────────────────────────────────────────────
    def state(self) -> dict:
        if not self.connected:                               # 離線：沒有位置可報，不拿舊的位置充數
            return {"x": None, "y": None, "yaw_deg": None, "place": None, "localization_ok": False,
                    "localization": self.be.localization_health()["why"], "connected": False}
        loc = self.be.localization()
        h = self.be.localization_health()
        why = h.get("why")
        if not h.get("ok") and getattr(self.be, "cuvslam", True) is False and not self.dry_run:
            why = ("Perceptor (cuVSLAM / Nav2) is not running on the robot: driving, following and re-localization "
                   "are unavailable until a person restarts it; do not call relocalize. look, find_person, "
                   "list_people and questions still work.")                  # 例如停掉在錄 bag（2026-12-02）
        return {"x": loc["x"], "y": loc["y"], "yaw_deg": loc["yaw_deg"], "place": loc["place"],
                "localization_ok": h.get("ok"), "localization": why}

    async def recover(self, problem: str):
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
        for p in getattr(r, "overlay_paths", []) or []:
            if p and p not in self.pending_images:
                self.pending_images.append(p)
        self.log(("[agent] ✅ 已重新定位：" if r.accepted else "[agent] ❌ 重新定位失敗：") + r.reason)
        return r

    async def _relocalize_once(self) -> bool:
        """開車途中定位不健康：修一次。成功回 True；失敗時修復 agent 已還原並停著。"""
        try:
            return (await self.recover(self.be.localization_health().get("why", ""))).accepted
        except RobotError as e:
            self.log(f"[agent] 無法自動重新定位：{e}")
            return False

    async def drive(self, fn, label: str, *, aborted_retries: int | None = None) -> str:
        """導航：定位壞掉就修一次再重試同一個目標；僅在定位正常卻遇到 Nav2 ABORTED 時冷靜等待後重試。"""
        retries = max(0, int(self.be.cfg.get("nav_aborted_retries", 0) if aborted_retries is None else aborted_retries))
        wait_s = max(0.0, float(self.be.cfg.get("nav_aborted_retry_wait_s", 15.0)))
        relocalized = False
        aborted_tries = 0
        while True:
            try:
                await fn()
                if relocalized:
                    return f"arrived at {label} (after automatic re-localization)"
                if aborted_tries:
                    return f"arrived at {label} (after {aborted_tries} ABORTED retry)"
                return f"arrived at {label}"
            except RobotError as e:
                msg = str(e)
                if not relocalized and "ocalization" in msg and not self.be.localization_health()["ok"]:
                    if not await self._relocalize_once():
                        raise RobotError(f"{e} Automatic re-localization did not succeed; a person must re-localize "
                                         "the robot before it can drive again.") from e
                    relocalized = True
                    continue
                if (
                    "ended with ABORTED" in msg
                    and aborted_tries < retries
                    and not getattr(self.be, "estopped", False)
                    and self.be.localization_health()["ok"]
                ):
                    aborted_tries += 1
                    self.log(f"[nav] {label} 遇到 ABORTED（定位正常），等待 {wait_s:.0f} s 後自動重試（{aborted_tries}/{retries}）")
                    if wait_s > 0:
                        await asyncio.sleep(wait_s)
                    if getattr(self.be, "estopped", False) or not self.be.localization_health()["ok"]:
                        raise
                    continue
                raise


__all__ = ["CATALOG", "MOVING_TOOLS", "OFFLINE_TOOLS", "SKILLS", "RobotSkill", "RobotSkills", "ToolSpec", "Turn", "pose_source",
           "skills_guide", "tool"]

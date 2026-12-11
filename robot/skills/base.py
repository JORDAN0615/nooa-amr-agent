"""Skill 和 tool 的定義方式（照 NOOA 官方：Skill 子類別的 docstring 是使用指引，方法是它的 API）。

  skill = 一個領域的「使用規則」＋「這個領域的 tools」，一個檔案一個 skill（navigation.py、people.py…）
  tool  = agent 能呼叫的一個動作：skill 裡標了 @tool 的 async 方法

寫一個 tool 只要在 skill 類別裡：

    @tool(moving=True)
    async def go_to_pose(self, x: Annotated[float, Field(description="map x in meters")], ...) -> str:
        \"\"\"給模型看的說明（什麼時候用、會發生什麼）。\"\"\"
        ...                                     # 回傳給模型看的結果；拒絕或失敗就丟 RobotError

    def check_go_to_pose(self, args: dict, turn: Turn) -> str | None:
        \"\"\"（選用）執行前的檢查：不能執行就回傳原因（原樣告訴模型）。\"\"\"

名稱、參數型別、參數說明、docstring 會自動變成：給模型的 tool 清單（rules 的 # Skills 段落）、
模型回答的欄位（OperatorAction）、執行前檢查、分派。不用再去 agent.py 改任何地方。
"""
from __future__ import annotations

import inspect
import typing
from dataclasses import dataclass, field
from typing import Any, ClassVar

from nooa import Skill
from pydantic.fields import FieldInfo


def tool(*, moving: bool, offline: bool = False):
    """標記 skill 的方法是一個 tool。moving=True：會讓車子動（「不要動」時不能用）。
    offline=True：車子沒連上也能用（只讀寫這台電腦上的資料，例如記憶庫、排程庫）。"""
    def deco(fn):
        fn.__robot_tool__ = {"moving": moving, "offline": offline}
        return fn
    return deco


@dataclass
class Param:
    name: str
    type: Any
    required: bool
    default: Any
    description: str


@dataclass
class ToolSpec:
    name: str
    skill: str           # 屬於哪個 skill（RobotSkill.name）
    moving: bool
    params: list[Param]
    doc: str
    offline: bool = False  # 車子沒連上也能用

    def signature(self) -> str:
        return f"{self.name}(" + ", ".join(p.name if p.required else f"{p.name}?" for p in self.params) + ")"


@dataclass
class Turn:
    """執行前檢查（check_<tool>）看得到的這句話狀況。"""
    request: str = ""
    history: list = field(default_factory=list)          # 這句話已經跑過的步驟（StepRecord）
    known: dict[str, dict] | None = None                 # 可以回去的位置：request_start、earlier_turns[i].ended_at
    earlier: list = field(default_factory=list)          # 這個對話前面幾句（PastTurn：request、outcome、ended_at）


def _clean(doc: str | None) -> str:
    return inspect.cleandoc(doc or "")


class RobotSkill(Skill):
    """所有機器人 skill 的基底（不會出現在給模型的清單裡）。"""

    name: ClassVar[str] = ""          # 程式用的名稱（navigation、people…）
    title: ClassVar[str] = ""         # 給模型看的標題

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx                # RobotSkills：後端、模型、dry_run、log、共用的開車與修定位

    @property
    def be(self):
        return self.ctx.be

    def close(self) -> None:
        """關掉這個 skill 開的資料庫（memory、schedule 的 _store）。換連線、換 agent 時呼叫。"""
        s = getattr(self, "_store", None)
        if s is not None:
            self._store = None
            s.close()

    @classmethod
    def tool_specs(cls) -> list[ToolSpec]:
        out = []
        for attr, fn in cls.__dict__.items():
            meta = getattr(fn, "__robot_tool__", None)
            if meta is None:
                continue
            hints = typing.get_type_hints(fn, include_extras=True)
            params = []
            for p in list(inspect.signature(fn).parameters.values())[1:]:
                typ, desc = hints.get(p.name, Any), ""
                if typing.get_origin(typ) is typing.Annotated:
                    typ, *extra = typing.get_args(typ)
                    desc = next((e.description for e in extra if isinstance(e, FieldInfo) and e.description), "")
                required = p.default is inspect.Parameter.empty
                params.append(Param(p.name, typ, required, None if required else p.default, desc))
            out.append(ToolSpec(attr, cls.name, meta["moving"], params, _clean(fn.__doc__), meta["offline"]))
        return out

    @classmethod
    def guide(cls, offline: bool = False) -> str:
        """給模型看的段落：這個 skill 的規則＋它的 tools。offline=True：只列車子沒連上也能用的 tools。"""
        lines = [f"## {cls.title} (`{cls.name}`)", "", _clean(cls.__doc__), "", "Tools:"]
        for t in cls.tool_specs():
            if offline and not t.offline:
                continue
            lines.append(f"- `{t.signature()}`{' — MOVES the robot' if t.moving else ' — does not move'}. "
                         + " ".join(t.doc.split()))
            for p in t.params:
                lines.append(f"  - `{p.name}`{'' if p.required else ' (optional)'}: {p.description}")
        return "\n".join(lines)

    def check(self, tool_name: str, args: dict, turn: Turn) -> str | None:
        fn = getattr(self, f"check_{tool_name}", None)
        return fn(args, turn) if fn else None

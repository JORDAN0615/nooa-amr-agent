"""導航 skill：開到地點或座標。真正開車的是 Ros2Backend.navigate / navigate_pose。"""
from __future__ import annotations

import math
import re
from typing import Annotated

from pydantic import Field

from robot.backend import RobotError
from robot.skills.base import RobotSkill, Turn, tool


def _numbers(text: str) -> list[float]:
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]


def pose_source(x: float, y: float, request: str, known: dict[str, dict]) -> str | None:
    """go_to_pose 的座標是從哪來的？要嘛是記錄過的位置（相差 5 cm 內），要嘛是操作員親口說的數字。
    都不是就回傳 None：模型自己編的或抄錯的座標不准開過去。"""
    for name, p in known.items():
        if p and p.get("x") is not None and math.dist((x, y), (p["x"], p["y"])) <= 0.05:
            return name
    nums = _numbers(request)
    if any(abs(x - n) < 1e-6 for n in nums) and any(abs(y - n) < 1e-6 for n in nums):
        return "operator's numbers"
    return None


class Navigation(RobotSkill):
    """Drive to a named place or to map coordinates.

    ### Positions you can return to

    The observation gives you positions recorded by the robot itself. Never invent coordinates.

    - `request_start`: where the robot was when THIS request was given.
    - `earlier_turns[i].ended_at`: where the robot was when an earlier request finished.

    How to read the operator:

    | The operator says | Go to |
    |---|---|
    | 走回來 / 回來 / 回去 / 回原本的地方 / come back / go back (no other place named) | `request_start` |
    | 回剛剛那裡 / 回到上一次的位置 / where you were before (refers to an earlier request) | the matching `earlier_turns[i].ended_at` (usually the last one) |
    | a named place (回家 = home, 前側走道 = front_aisle, …) | `go_to_place` with that place |
    | explicit coordinates | `go_to_pose` with exactly those numbers |

    For `go_to_pose`, copy x, y and yaw_deg exactly from one of these sources. Code checks this.
    A place name that is not in `places` (e.g. 廚房 when there is no kitchen): use `ask_operator`, name the
    known places, and ask which one they mean (or whether to add a new place). Do not just `finish`.
    In a request like "go to X, then come back", `request_start` is the place to come back to.
    """

    name = "navigation"
    title = "Navigation"

    @tool(moving=True)
    async def go_to_place(self, place: Annotated[str, Field(description="one of the keys of `places`.")]) -> str:
        """Drive to a named place. Match the request to a place only when its desc clearly names the same
        location."""
        p = self.be.places[place]
        if self.ctx.dry_run:
            await self.be.wait_localization_settled()
            return f"[dry-run] would drive to {place} ({p['x']}, {p['y']}, {p['yaw']}°)"
        return await self.ctx.drive(lambda: self.be.navigate(place), place)

    def check_go_to_place(self, args: dict, turn: Turn) -> str | None:
        if args["place"] not in self.be.places:
            return f"unknown place {args['place']!r}; known places: {list(self.be.places)}"
        return None

    @tool(moving=True)
    async def go_to_pose(self, x: Annotated[float, Field(description="map x in meters.")],
                         y: Annotated[float, Field(description="map y in meters.")],
                         yaw_deg: Annotated[float, Field(description="heading in degrees (0 = +x, "
                                                                     "counter-clockwise).")] = 0.0) -> str:
        """Drive to map coordinates copied exactly from request_start, earlier_turns[i].ended_at, or numbers
        the operator gave."""
        b = self.be.cfg["bounds"]
        if not (b["x_min"] <= x <= b["x_max"] and b["y_min"] <= y <= b["y_max"]):
            raise RobotError(f"Pose ({x}, {y}) is outside the allowed area {b}.")
        if self.ctx.dry_run:
            await self.be.wait_localization_settled()
            return f"[dry-run] would drive to ({x:.2f}, {y:.2f}, {yaw_deg:.0f}°)"
        return await self.ctx.drive(lambda: self.be.navigate_pose(x, y, yaw_deg), f"({x:.2f}, {y:.2f})")

    def check_go_to_pose(self, args: dict, turn: Turn) -> str | None:
        x, y = args["x"], args["y"]
        b = self.be.cfg["bounds"]
        if not (b["x_min"] <= x <= b["x_max"] and b["y_min"] <= y <= b["y_max"]):
            return f"({x}, {y}) is outside the allowed area {b}"
        if turn.known is not None and pose_source(x, y, turn.request, turn.known) is None:
            return (f"({x}, {y}) is not a recorded position (request_start, earlier_turns[i].ended_at) "
                    "and not numbers the operator gave; copy the coordinates exactly")
        return None

"""導航 skill：開到地點或座標。真正開車的是 Ros2Backend.navigate / navigate_pose。"""
from __future__ import annotations

import math
import re
from typing import Annotated

from pydantic import Field

from robot.backend import RobotError
from robot.geometry import Pose2D
from robot.parking import Grid, footprint_clear
from robot.skills.base import RobotSkill, Turn, tool


def _numbers(text: str) -> list[float]:
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]


def _operator_pairs(text: str) -> list[tuple[float, float]]:
    """操作員說的座標：相鄰的兩個數字（「(1.5, -2)」「x=1.5 y=-2」），或標了 x、y 的（「y=-2 x=1.5」）。
    以前只要兩個數字各自出現在句子裡就算：「去 204 拍 3 張，再去 (1, 2)」連 (3, 2) 都會過（2026-12-07）。"""
    nums = _numbers(text)
    xs = [float(n) for n in re.findall(r"(?<![A-Za-z])[xX]\s*[=:：]?\s*(-?\d+(?:\.\d+)?)", text)]
    ys = [float(n) for n in re.findall(r"(?<![A-Za-z])[yY]\s*[=:：]?\s*(-?\d+(?:\.\d+)?)", text)]
    return list(zip(nums, nums[1:])) + [(a, b) for a in xs for b in ys]


def pose_source(x: float, y: float, request: str, known: dict[str, dict]) -> str | None:
    """go_to_pose 的座標是從哪來的？要嘛是記錄過的位置（相差 5 cm 內），要嘛是操作員親口說的一組座標。
    都不是就回傳 None：模型自己編的或抄錯的座標不准開過去。"""
    for name, p in known.items():
        if p and p.get("x") is not None and math.dist((x, y), (p["x"], p["y"])) <= 0.05:
            return name
    if any(abs(x - a) < 1e-6 and abs(y - b) < 1e-6 for a, b in _operator_pairs(request)):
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
    | 轉 X 度 / 向左轉 / 右轉 / 轉身 / 掉頭 / turn left/right / turn around (no place named) | `turn`: left = positive, right = negative; 轉身 / 掉頭 / turn around = 180 |

    Turning in place is always `turn`, never `go_to_pose` with the same x, y: Nav2 cannot plan a path to
    the cell the robot is standing on when it is near a desk or boxes (2026-12-01: 轉90度向左 failed that way).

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
            checked = await self._dry_run_check(p["x"], p["y"], p["yaw"], place)
            return f"[dry-run] would drive to {place} ({p['x']}, {p['y']}, {p['yaw']}°); {checked}"
        return await self.ctx.drive(lambda: self.be.navigate(place), place)

    async def _dry_run_check(self, x: float, y: float, yaw_deg: float, label: str) -> str:
        """dry-run 也要真的檢查：車身停在目標時有沒有壓到障礙物（global costmap）、Nav2 算不算得出路。
        不開車。檢查不過就丟錯，跟真的開會失敗一樣（2026-12-01 rear_aisle 朝向錯、車身碰牆，舊 dry-run 照樣說好）。"""
        await self.be.wait_localization_settled()
        done = []
        if hasattr(self.be, "costmap"):
            pk = self.be.cfg.get("object_nav", {}).get("parking", {})
            if pk.get("footprint"):
                grid = Grid.from_msg(await self.be.costmap())
                if not footprint_clear(grid, Pose2D(x, y, math.radians(yaw_deg)), pk["footprint"],
                                       pk.get("margin_m", 0.05), pk.get("blocked_cost", 100)):
                    raise RobotError(f"The robot would not fit at {label} facing {yaw_deg:.0f}°: its footprint "
                                     "touches an obstacle or unknown area in the global costmap.")
                done.append("the robot fits there (costmap)")
        if hasattr(self.be, "plan_ok"):
            ok, why = await self.be.plan_ok(x, y, yaw_deg)
            if not ok:
                raise RobotError(f"Nav2 cannot plan a path to {label} ({why}).")
            done.append(f"Nav2 can plan a path ({why})")
        return "checked: " + ", ".join(done) if done else "not checked (no costmap or planner)"

    @tool(moving=True)
    async def turn(self, angle_deg: Annotated[float, Field(description=(
            "degrees to turn in place: positive = left (counter-clockwise), negative = right; -180..180."))]) -> str:
        """Turn in place by angle_deg. Uses Nav2's spin, which checks the robot footprint and stops if the turn
        would hit something. No path planning, so it works next to desks and boxes."""
        if not -180.0 <= angle_deg <= 180.0:
            raise RobotError(f"turn of {angle_deg:.0f}° refused: use -180..180 (positive = left).")
        if self.ctx.dry_run:
            return f"[dry-run] would turn {angle_deg:+.0f}° in place ({'left' if angle_deg > 0 else 'right'})"
        n = max(1, math.ceil(abs(angle_deg) / 90.0))           # Ros2Backend.spin 一次最多 ±90°
        for _ in range(n):
            await self.be.spin(angle_deg / n)
        st = self.ctx.state()
        return f"turned {angle_deg:+.0f}° in place; now at ({st['x']:.2f}, {st['y']:.2f}) facing {st['yaw_deg']:.0f}°"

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
            checked = await self._dry_run_check(x, y, yaw_deg, f"({x:.2f}, {y:.2f})")
            return f"[dry-run] would drive to ({x:.2f}, {y:.2f}, {yaw_deg:.0f}°); {checked}"
        return await self.ctx.drive(lambda: self.be.navigate_pose(x, y, yaw_deg), f"({x:.2f}, {y:.2f})")

    def check_go_to_pose(self, args: dict, turn: Turn) -> str | None:
        x, y = args["x"], args["y"]
        b = self.be.cfg["bounds"]
        if not (b["x_min"] <= x <= b["x_max"] and b["y_min"] <= y <= b["y_max"]):
            return f"({x}, {y}) is outside the allowed area {b}"
        if turn.known is not None and pose_source(x, y, turn.request, turn.known) is None:
            return (f"({x}, {y}) is not a recorded position (request_start, earlier_turns[i].ended_at) "
                    "and not a coordinate pair the operator gave (two numbers next to each other, or x=… y=…); "
                    "copy the coordinates exactly, or ask the operator")
        return None

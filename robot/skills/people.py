"""跟隨人 skill：看到哪些人、跟著某個編號的人。偵測、編號、安全規則都在車上
（car/nooa_follow 的 person_follower + yolo_ros），這裡只送指令、收狀態（Ros2Backend.people / follow_person）。"""
from __future__ import annotations

from typing import Annotated

from pydantic import Field

from robot.backend import RobotError
from robot.skills.base import RobotSkill, Turn, tool


def _side(bearing_deg: float) -> str:
    b = bearing_deg
    if abs(b) <= 15:
        return "straight ahead"
    return f"{abs(b):.0f}° to the {'left' if b > 0 else 'right'}"


class People(RobotSkill):
    """See people and follow one of them.

    - People get numbers (1號, 2號, …) from the tracker on the robot; the operator sees the same numbers on
      the camera view. 跟著 1 號 / follow person 1 → `follow_person` with `person_id` 1. Use the number the
      operator said; do not swap it for another person.
    - Following and walking over are DIFFERENT. `follow_person` is only for 跟著 / 跟隨 / follow (keep going
      after the person). 走到人旁邊 / 走過去找他 / 過來我這邊 / go to that person / come to me is a one-time
      approach: use `go_to_object` with object "person" (add what the operator said about them, e.g.
      "person in a blue shirt"), never `follow_person`.
    - 現在看到幾個人 / 誰在前面 → `list_people` (it does not move).
    - 跟著他 / 跟著我 without a number: call `list_people` first. Exactly one person in view → follow that one.
      Several → `ask_operator` which number. Nobody → say so with `finish`.
    - Set `minutes` only if the operator gave a time.
    - `follow_person` keeps running until the operator says stop, the person is lost, or the time limit; the
      robot code handles all of that. When it ends, report how it ended (`finish`); if the person was lost,
      say where they were last seen. Do not start following again unless the operator asks.
    """

    name = "people"
    title = "Following a person"

    @tool(moving=False)
    async def list_people(self) -> str:
        """The people the robot sees now, each with a number (1, 2, ...) given by the tracker on the robot,
        distance and direction."""
        ps = (await self.be.people())["people"]
        if not ps:
            return "no people in view now"
        return "people in view: " + "; ".join(
            f"person {p['id']}: {p['dist_m']:.1f} m away, {_side(p['bearing_deg'])}, at map ({p['x']}, {p['y']})"
            for p in ps)

    @tool(moving=True)
    async def follow_person(self, person_id: Annotated[int, Field(description=(
                                "the person's number from list_people (the operator says e.g. '1號' / "
                                "'person 1')."))],
                            minutes: Annotated[float | None, Field(description=(
                                "how long to follow at most, only if the operator said so."))] = None) -> str:
        """Keep following that person until the operator says stop, the person is lost, or the time limit.
        person_id must be a number the operator said or one from list_people."""
        if self.ctx.dry_run:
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
                self.ctx.log(f"[follow] {st['state']}" + (f"（離 {person_id} 號 {d} m）" if d is not None else "")
                             + (f"：{st['reason']}" if st.get("reason") else ""))
        st = await self.be.follow_person(person_id, max_s, on_status=on_status)
        text = (f"followed person {person_id} for {st['elapsed_s']:.0f} s; ended: {st['state']} "
                f"({st['reason']})")
        if st["state"] in ("stopped", "lost", "timeout"):  # 正常的結束方式
            return text
        raise RobotError(text)

    def check_follow_person(self, args: dict, turn: Turn) -> str | None:
        cap = self.be.cfg.get("follow", {}).get("max_minutes", 5)
        m = args.get("minutes")
        if m is not None and not (0 < m <= cap):
            return f"minutes must be between 0 and {cap}"
        return None

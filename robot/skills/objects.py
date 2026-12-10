"""找東西 skill：三顆相機一起找物體（前方優先）、走到物體前。真正做事的是 robot/object_nav.py（偵測、深度、停車點）。"""
from __future__ import annotations

import math
from typing import Annotated

from pydantic import Field

from robot.object_nav import go_to_object
from robot.skills.base import RobotSkill, tool

OBJECT = Field(description="short ENGLISH description of a thing, e.g. 'water bottle on the floor'.")


class Objects(RobotSkill):
    """Find things (box, bottle, chair...) with the robot's cameras, and drive to them. Things are not named
    places.

    - `object` must be a short English noun phrase with visual attributes: "blue water bottle",
      "red chair", "cardboard box".
    - Add where it is only if the operator said so: "water bottle on the floor", "cup on the table".
    - A person counts as a thing for walking over once: 走到人旁邊 / 過來我這邊 → `go_to_object` with
      "person" (it stops in front of them and does not keep following; following is `follow_person`).
    - The robot searches its FRONT camera first; if the thing is not there, its LEFT and RIGHT cameras.
      Together they see about 290° around the robot, but not straight behind it. The result says which
      camera saw it. You do not need to turn the robot before `look_for` / `go_to_object`.
    - If the thing is not found, report that; do not search by driving around unless asked.
    - Taking the operator to a thing (帶我去找滅火器 / 帶我去垃圾桶那邊 / 去找紙箱) when it may be out of view:
      1. `go_to_object` from here first.
      2. If it is not found, check memory: `recall` with `keyword` = the shortest Traditional Chinese word a
         photo description would use (滅火器, 背包, 箱, 瓶, 椅子), `hours` = the period the operator gave or 72,
         no `at_place`. If there are no records, you may `recall` ONCE more with one other common word for the
         same thing (滅火器 → 消防, 垃圾桶 → 垃圾).
      3. Take the newest record that shows the thing and has a place name (not just a spot), `go_to_place`
         there, then `go_to_object` again with the same object. Retrying it at the new place is expected.
         Go to ONE place only, even if other records name other places.
      4. `finish` saying where the robot ended up, and where and when the thing was last recorded. If memory
         has no such record, the newest one has only a spot, `go_to_place` fails, or `go_to_object` fails again
         there, stop and say what you checked (cameras here, memory, that place) and which other places the
         records name; do not drive anywhere else to look unless the operator asks.
    - 某某在哪 / 有沒有看到 X (only asking, not to go): `look_for`; if it is not found, `recall` as in step 2 and
      say where and when it was last recorded. Do not move.
    """

    name = "objects"
    title = "Finding things"

    @tool(moving=False)
    async def look_for(self, object: Annotated[str, OBJECT]) -> str:
        """Look for a thing with all three cameras (front preferred) and report where it is,
        without moving. Use when the operator only asks whether/where something is."""
        fix = await go_to_object(self.be, self.ctx.locator, object, go=False, log=self.ctx.log)
        s = fix.summary()
        return (f"found '{object}' with the {fix.camera} camera, {math.hypot(*fix.object_base[:2]):.2f} m away ({fix.object_base[0]:.2f} m "
                f"ahead, {fix.object_base[1]:+.2f} m left), {fix.object_base[2]:.2f} m above the floor, at map "
                f"{tuple(s['object_map'])}; image {fix.image}")

    @tool(moving=True)
    async def go_to_object(self, object: Annotated[str, OBJECT]) -> str:
        """Find a thing with all three cameras (front preferred) and drive to stop in front of
        it, facing it."""
        if self.ctx.dry_run:
            fix = await go_to_object(self.be, self.ctx.locator, object, go=False, log=self.ctx.log)
            g = fix.goal
            return f"[dry-run] found '{object}' with the {fix.camera} camera; would stop at ({g.x:.2f}, {g.y:.2f}, {g.yaw_deg:.0f}°) facing it"
        holder = {}

        async def once():
            holder["fix"] = await go_to_object(self.be, self.ctx.locator, object, go=True, log=self.ctx.log)
        r = await self.ctx.drive(once, f"'{object}'")
        g = holder["fix"].goal
        return f"{r}: stopped at ({g.x:.2f}, {g.y:.2f}, {g.yaw_deg:.0f}°) facing it (seen by the {holder['fix'].camera} camera)"

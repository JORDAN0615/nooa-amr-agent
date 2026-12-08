"""看畫面 skill：拍相機，照片附在下一步給規劃模型自己看（不另外問一個 VLM）。

規劃模型本身看得懂圖片，而且知道整段對話在做什麼，所以「前面有什麼」「門有沒有關」由它直接看圖回答。
look() 只負責拍照；RobotAgent 把照片放進下一步的 images，之後就不再附（要再看就再 look）。
2026-12-08 起車上有左、前、右三顆 ZED X：預設三顆一起拍，拼成一張「左｜前｜右」附給模型（一張圖比三張省、
模型也比較好對照方向）；camera=front / left / right 只拍那一顆，看得比較清楚。
"""
from __future__ import annotations

import asyncio
from typing import Annotated

from pydantic import Field

from robot.backend import RobotError
from robot.paths import project_path, stamp
from robot.photo import camera_strip, photo_problem
from robot.skills.base import RobotSkill, Turn, tool

LABELS = {"left": "LEFT camera (robot's left side)", "front": "FRONT camera", "right": "RIGHT camera (robot's right side)"}


class Vision(RobotSkill):
    """Look through the robot's cameras and answer from the photo yourself.

    - The robot has three cameras: LEFT, FRONT and RIGHT. Each sees about 110° wide; together about 290°
      around the robot. Directly behind the robot is not visible. The cameras are low (about knee height).
    - Questions about what is around the robot or what something looks like (前面有什麼 / 左邊有什麼 /
      門有沒有關 / 地上有沒有東西 / 那個人穿什麼) → `look`, then answer from the photo with `finish`.
    - `look` with no camera gives ONE picture with three panels side by side: LEFT | FRONT | RIGHT. They run
      around the robot in order: the LEFT panel looks out the robot's left side (its left edge points toward
      the rear-left, its right edge toward the front-left); FRONT is straight ahead; the RIGHT panel looks out
      the right side (its left edge points toward the front-right, its right edge toward the rear-right).
      Neighbouring panels overlap a little at the front corners.
    - Need more detail on one side → `look` with camera `front`, `left` or `right` (that camera only, larger).
    - The photo is attached to your NEXT step only (in `images`). Describe what you see in that step's
      `reason` or in your `finish` message; it will not be attached again. Call `look` again for a new view.
    - Say only what is visible, and say which side it is on. If the photo is unclear or the thing is not
      in view, say so; do not guess.
    - To know WHERE an object is or to drive to it, use `look_for` / `go_to_object` (they measure its
      position with depth, front camera only for now); `look` gives no positions.
    """

    name = "vision"
    title = "Looking with the cameras"

    @tool(moving=False)
    async def look(self, camera: Annotated[str, Field(description=(
            "'' (default) = left, front and right cameras together in one picture; 'front', 'left' or "
            "'right' = only that camera, larger."))] = "") -> str:
        """Take photos with the robot's cameras now (all three by default). The picture is attached to your
        next step."""
        d = project_path(self.be.cfg.get("agent_image_dir", "runs/agent_images"))
        st = stamp()
        names = [camera] if camera and camera != "all" else self.be.camera_names()
        shots = await asyncio.gather(*(self.be.snapshot(d / f"{st}_look_{n}.jpg", camera=n) for n in names),
                                     return_exceptions=True)
        got, missing = {}, {}
        for n, r in zip(names, shots):
            why = (str(r) if isinstance(r, RobotError) else repr(r)) if isinstance(r, BaseException) \
                else photo_problem(r)              # 壞掉的照片（傳輸中斷）不要附給模型：模型伺服器會整個拒絕
            if why:
                missing[n] = why
            else:
                got[n] = r
        if not got:
            raise RobotError("the camera photo could not be read ("
                             + "; ".join(f"{n}: {w}" for n, w in missing.items()) + "); try look again")
        if len(names) == 1:
            photo = got[names[0]]
        else:
            photo = await asyncio.to_thread(camera_strip, [(LABELS.get(n, n), got.get(n), missing.get(n, ""))
                                                           for n in names], d / f"{st}_look.jpg")
        self.ctx.pending_images.append(photo)
        s = self.ctx.state()
        where = (f" at ({s['x']:.2f}, {s['y']:.2f}), facing {s['yaw_deg']:.0f}°" if s.get("x") is not None
                 else " (robot position unknown: localization is not running)")   # Perceptor 停掉時也能看
        which = (f"the {names[0]} camera" if len(names) == 1 else
                 "the " + ", ".join(n for n in names if n in got) + " cameras")
        out = f"photo taken with {which}{where}; it is attached to your next step ({photo.name})"
        if len(names) > 1:
            out += "; one picture, panels left to right: " + " | ".join(n.upper() for n in names)
        if missing:
            out += "; no photo from " + "; ".join(f"{n} ({w})" for n, w in missing.items())
        return out

    def check_look(self, args: dict, turn: Turn) -> str | None:
        c = args.get("camera") or ""
        names = self.be.camera_names()
        if c and c != "all" and c not in names:
            return f"camera must be one of {names}, or empty for all of them"
        return None

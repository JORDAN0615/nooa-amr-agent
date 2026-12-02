"""看畫面 skill：拍前鏡頭，照片附在下一步給規劃模型自己看（不另外問一個 VLM）。

規劃模型本身看得懂圖片，而且知道整段對話在做什麼，所以「前面有什麼」「門有沒有關」由它直接看圖回答。
look() 只負責拍照；RobotAgent 把照片放進下一步的 images，之後就不再附（要再看就再 look）。
"""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image as PILImage

from robot.backend import RobotError
from robot.skills.base import RobotSkill, tool


class Vision(RobotSkill):
    """Look through the robot's front camera and answer from the photo yourself.

    - Questions about what is in front of the robot or what it looks like (前面有什麼 / 門有沒有關 /
      地上有沒有東西 / 那個人穿什麼) → `look`, then answer from the photo with `finish`.
    - The photo is attached to your NEXT step only (in `images`). Describe what you see in that step's
      `reason` or in your `finish` message; it will not be attached again. Call `look` again for a new view.
    - Left of the photo = the robot's left. The camera is low (about knee height) and faces forward; you
      cannot see behind or to the sides.
    - Say only what is visible. If the photo is unclear or the thing is not in view, say so; do not guess.
    - To know WHERE an object is or to drive to it, use `look_for` / `go_to_object` (they measure its
      position with depth); `look` gives no positions.
    """

    name = "vision"
    title = "Looking with the camera"

    @tool(moving=False)
    async def look(self) -> str:
        """Take a photo with the front camera now. The photo is attached to your next step."""
        d = Path(self.be.cfg.get("agent_image_dir", "runs/agent_images"))
        p = await self.be.snapshot(d / f"{time.strftime('%Y%m%d_%H%M%S')}_look.jpg")
        try:                                       # 壞掉的照片（傳輸中斷）不要附給模型：模型伺服器會整個拒絕
            with PILImage.open(p) as im:
                im.verify()
        except Exception as e:
            raise RobotError(f"the camera photo could not be read ({e}); try look again") from e
        self.ctx.pending_images.append(p)
        st = self.ctx.state()
        where = (f" at ({st['x']:.2f}, {st['y']:.2f}), facing {st['yaw_deg']:.0f}°" if st.get("x") is not None
                 else " (robot position unknown: localization is not running)")   # Perceptor 停掉時也能看
        return f"photo taken with the front camera{where}; it is attached to your next step ({p.name})"

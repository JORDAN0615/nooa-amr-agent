"""看到東西就走過去：前鏡頭彩色 + 深度 → 物體在 map 的座標 → 停在物體前面、面向它。

    uv run python -m robot.object_nav "紙箱"            # 只算座標、存圖，車子不動
    uv run python -m robot.object_nav --go "紙箱"       # 算完直接送 Nav2 走過去
    uv run python -m robot.object_nav --url ws://127.0.0.1:9090 --go "red box"   # 假 Perceptor

分層（跟 recovery_agent 一樣：模型提出，確定性程式驗證）：
  System 2  ObjectLocator（NOOA Predict）：看彩色畫面，回答物體的框（像素）或「看不到」。
  System 1  這裡的確定性程式：
              ① 車子停著時拍一組彩色、深度、CameraInfo，並記下拍照當下的位置（前後比對，動了就不算）
              ② 框 → 深度圖上的對應區域（兩個鏡頭內參不同、左右差 2.4 cm，要換算）→ 框中央深度的中位數
              ③ 像素 + 深度 → 相機座標 → 車子座標 → map（robot/geometry.py）
              ④ 檢查：看得到、深度夠、距離和高度合理、停車點在允許範圍內
              ⑤ 停車點 = 物體前方 standoff_m、面向物體 → Ros2Backend.navigate_pose（Nav2 自己避障）
  System 0  Nav2。

深度量到的是物體「朝向相機那一面」，所以 standoff 是從物體表面算起。
物體在 map 的位置是用拍照當下的定位算的：定位不健康就不做（跟送導航目標同一套檢查）。
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")  # 172.17.5.206:8080 不需要金鑰

from pydantic import BaseModel, Field

from nooa import Agent, Image, strategy
from nooa.strategies import PredictStrategy

from robot.backend import RobotError
from robot.geometry import (CameraIntrinsics, CameraMount, Pose2D, base_pose_to_map, base_to_map,
                            optical_to_base, pixel_to_optical, robust_depth, standoff_goal)

DEFAULTS = {"standoff_m": 0.6, "min_range_m": 0.4, "max_range_m": 5.0, "min_height_m": -0.3,
            "max_height_m": 2.5, "min_box_px": 8, "locate_timeout_s": 60, "capture_timeout_s": 8,
            "image_dir": "runs/object_images"}


# ── System 2：在畫面上找東西 ─────────────────────────────────────
class Target(BaseModel):
    found: bool
    bbox: list[float] | None = Field(None, description="[x1, y1, x2, y2] in pixels of the given image")
    reason: str


class ObjectLocator(Agent):
    """You locate objects in a mobile robot's forward camera image."""

    @strategy(PredictStrategy())
    async def locate(self, image: Image, target: str, width: int, height: int) -> Target:
        """Find `target` in `image` (width x height pixels; left of image = robot's left).
        Return the tight bounding box of the single best match in pixels of this image.
        If several match, pick the one the operator most likely means (the most prominent / closest).
        If it is not clearly visible, found=false and bbox=null; never guess."""
        ...


class LlmLocator:
    def __init__(self, llm):
        self.llm = llm

    async def locate(self, image_path: Path, target: str, width: int, height: int) -> Target:
        return await ObjectLocator(llm=self.llm).locate(Image.from_file(str(image_path)), target, width, height)


# ── System 1：幾何 ──────────────────────────────────────────────
class _Rows:
    """把一維深度陣列當成 depth[row][col] 用（給 geometry.robust_depth），不複製整張圖。"""

    def __init__(self, data, width: int, height: int):
        self.d, self.w, self.h = data, width, height

    def __len__(self):
        return self.h

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[r] for r in range(*i.indices(self.h))]
        return self.d[i * self.w:(i + 1) * self.w]


def color_box_to_depth(box, Kc: CameraIntrinsics, Kd: CameraIntrinsics,
                       d_left: float, d_up: float, z: float | None):
    """彩色圖上的框 → 深度圖上同一塊區域。兩個鏡頭平行、朝前，但內參不同，位置差 (d_left, d_up)
    （深度鏡頭減彩色鏡頭，base_link 的左、上，公尺）。z 不知道時先忽略位置差（2 m 時約 7 px）。"""
    def one(u, v):
        xn, yn = (u - Kc.cx) / Kc.fx, (v - Kc.cy) / Kc.fy
        if z:                                   # optical x 右 = -左，y 下 = -上
            xn, yn = xn + d_left / z, yn + d_up / z
        return Kd.fx * xn + Kd.cx, Kd.fy * yn + Kd.cy
    (a, b), (c, d) = one(box[0], box[1]), one(box[2], box[3])
    return a, b, c, d


@dataclass
class ObjectFix:
    target: str
    bbox: tuple[float, float, float, float]
    depth_m: float
    object_base: tuple[float, float, float]     # 物體表面在車子座標（前, 左, 上）
    object_map: tuple[float, float]
    goal: Pose2D                                 # 送 Nav2 的停車點（map）
    robot: Pose2D                                # 拍照當下車子的位置
    image: Path
    reason: str

    def summary(self) -> dict:
        return {"target": self.target, "bbox": [round(v) for v in self.bbox], "depth_m": round(self.depth_m, 2),
                "object_base": [round(v, 2) for v in self.object_base],
                "object_map": [round(v, 2) for v in self.object_map],
                "goal": {"x": round(self.goal.x, 2), "y": round(self.goal.y, 2), "yaw_deg": round(self.goal.yaw_deg, 1)},
                "robot": {"x": round(self.robot.x, 2), "y": round(self.robot.y, 2),
                          "yaw_deg": round(self.robot.yaw_deg, 1)},
                "image": str(self.image), "reason": self.reason}


def _mount(backend, frame_key: str, fallback_key: str) -> CameraMount:
    cam = backend.cfg["camera"]
    tf = backend.static_transform(cam["base_frame"], cam[frame_key])
    if tf is not None:
        return CameraMount.from_transform(tf)
    if fallback_key in cam:
        return CameraMount.level(*cam[fallback_key])
    raise RobotError(f"No /tf_static from {cam['base_frame']} to {cam[frame_key]} and no {fallback_key} "
                     "in perceptor.yaml; cannot place the camera on the robot.")


def locate_in_map(cap: dict, target: str, t: Target, backend, cfg: dict) -> ObjectFix:
    """模型的框 + 這組照片 → 物體位置與停車點。任何一項不合理就丟 RobotError（原因會給人看）。"""
    if not t.found or not t.bbox:
        raise RobotError(f"Cannot see '{target}' in the front camera: {t.reason}")
    Kc = CameraIntrinsics.from_camera_info(cap["color_info"])
    Kd = CameraIntrinsics.from_camera_info(cap["depth_info"])
    if len(t.bbox) != 4:
        raise RobotError(f"Bad bounding box {t.bbox}.")
    x1, y1, x2, y2 = t.bbox
    x1, x2 = sorted((max(0.0, min(Kc.width, x1)), max(0.0, min(Kc.width, x2))))
    y1, y2 = sorted((max(0.0, min(Kc.height, y1)), max(0.0, min(Kc.height, y2))))
    if x2 - x1 < cfg["min_box_px"] or y2 - y1 < cfg["min_box_px"]:
        raise RobotError(f"The box for '{target}' is too small or outside the image ({t.bbox}).")
    box = (x1, y1, x2, y2)

    cm, dm = _mount(backend, "color_frame", "color_mount"), _mount(backend, "depth_frame", "depth_mount")
    d_left, d_up = dm.y - cm.y, dm.z - cm.z
    d = cap["depth"]
    rows = _Rows(d["data"], d["width"], d["height"])
    z = None
    for _ in range(2):                          # 先用沒校正的位置取一次深度，再用那個深度校正位置差
        try:
            z = robust_depth(rows, color_box_to_depth(box, Kc, Kd, d_left, d_up, z)) * d["scale"]
        except ValueError as e:
            raise RobotError(f"No usable depth on '{target}' ({e}); it may be too close, too far, "
                             "shiny or black.") from e
    u, v = (x1 + x2) / 2, (y1 + y2) / 2
    fwd, left, up = optical_to_base(pixel_to_optical(u, v, z, Kc), cm)
    rng = math.hypot(fwd, left)
    if not cfg["min_range_m"] <= rng <= cfg["max_range_m"]:
        raise RobotError(f"'{target}' is {rng:.2f} m away; only {cfg['min_range_m']}–{cfg['max_range_m']} m "
                         "is trusted for depth.")
    if not cfg["min_height_m"] <= up <= cfg["max_height_m"]:
        raise RobotError(f"'{target}' would be {up:.2f} m above the floor, which is implausible; "
                         "the box or depth is probably wrong.")
    r = cap["robot"]
    robot = Pose2D(r["x"], r["y"], math.radians(r["yaw"]))
    try:
        goal = base_pose_to_map(standoff_goal(fwd, left, cfg["standoff_m"]), robot)
    except ValueError as e:
        raise RobotError(f"'{target}': {e}") from e
    b = backend.cfg["bounds"]
    if not (b["x_min"] <= goal.x <= b["x_max"] and b["y_min"] <= goal.y <= b["y_max"]):
        raise RobotError(f"The stop point in front of '{target}' ({goal.x:.2f}, {goal.y:.2f}) is outside "
                         f"the allowed area {b}.")
    return ObjectFix(target, box, z, (fwd, left, up), base_to_map(fwd, left, robot), goal, robot,
                     cap["color_path"], t.reason)


def _save(fix: ObjectFix | None, cap: dict, target: str, t: Target | None, error: str | None) -> None:
    """每次都留下照片旁邊的 JSON（和畫好框的圖，有 Pillow 時），事後查為什麼走錯／沒走。"""
    p = Path(cap["color_path"])
    rec = fix.summary() if fix else {"target": target, "image": str(p),
                                     "model": t.model_dump() if t else None}
    rec["error"] = error
    p.with_suffix(".json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    if not (t and t.bbox):
        return
    try:
        from PIL import Image as PImage, ImageDraw
        im = PImage.open(p).convert("RGB")
        ImageDraw.Draw(im).rectangle([round(v) for v in t.bbox], outline=(255, 0, 0), width=4)
        im.save(p.with_name(p.stem + "_box.jpg"))
    except Exception:
        pass                                     # 假相機的 JPEG 打不開，或沒裝 Pillow：只是少一張圖


async def go_to_object(backend, locator, target: str, go: bool = True, log=print) -> ObjectFix:
    """在目前畫面裡找 target，算出停車點；go=True 就送 Nav2 走過去。找不到或不合理就丟 RobotError，車子不動。"""
    cfg = {**DEFAULTS, **backend.cfg.get("object_nav", {})}
    await backend.wait_localization_settled()   # 物體座標是用現在的定位算的
    cap = await backend.capture_rgbd(cfg["image_dir"], timeout=cfg["capture_timeout_s"])
    c = cap["color_info"]
    log(f"[object] 拍照：{cap['color_path']}，車子在 ({cap['robot']['x']:.2f}, {cap['robot']['y']:.2f}, "
        f"{cap['robot']['yaw']:.0f}°)")
    t = fix = None
    try:
        try:
            t = await asyncio.wait_for(locator.locate(cap["color_path"], target, c["width"], c["height"]),
                                       cfg["locate_timeout_s"])
        except asyncio.TimeoutError as e:
            raise RobotError(f"The model did not answer within {cfg['locate_timeout_s']} s.") from e
        log(f"[object] 模型：found={t.found} bbox={t.bbox}（{t.reason}）")
        fix = locate_in_map(cap, target, t, backend, cfg)
    except RobotError as e:
        _save(None, cap, target, t, str(e))
        raise
    _save(fix, cap, target, t, None)
    s = fix.summary()
    log(f"[object] {target}：深度 {s['depth_m']} m，車子座標 {s['object_base']}，map {s['object_map']}；"
        f"停車點 {s['goal']}")
    if go:
        # 拍照後到這裡車子沒動（navigate_pose 會再檢查一次定位和範圍）
        await backend.navigate_pose(fix.goal.x, fix.goal.y, fix.goal.yaw_deg)
        log(f"[object] 已到 {target} 前面：{backend.localization()}")
    return fix


# ── 指令列 ──────────────────────────────────────────────────────
async def main(target: str, url: str | None, go: bool) -> None:
    from nooa.unifiedllm import get_llm_client
    from robot.ros2_backend import Ros2Backend
    llm = get_llm_client("deepseek")
    try:
        async with Ros2Backend(url=url) as robot:
            await asyncio.sleep(0.3)
            await robot.start_cuvslam()
            await robot.start_nvblox()
            await asyncio.sleep(1.2)
            try:
                fix = await go_to_object(robot, LlmLocator(llm), target, go=go)
            except RobotError as e:
                print("❌", e)
                return
            print(("✅ 已走到：" if go else "（沒有送出目標，加 --go 才會走）結果：")
                  + json.dumps(fix.summary(), ensure_ascii=False))
    finally:
        await llm.aclose()


if __name__ == "__main__":
    args, url, go = sys.argv[1:], None, False
    while args and args[0].startswith("--"):
        if args[0] == "--url":
            url, args = args[1], args[2:]
        elif args[0] == "--go":
            go, args = True, args[1:]
        else:
            sys.exit(f"unknown option {args[0]}")
    if not args:
        sys.exit(__doc__)
    asyncio.run(main(" ".join(args), url, go))

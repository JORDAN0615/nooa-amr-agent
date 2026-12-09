"""看到東西就走過去：相機彩色 + 深度 → 物體在 map 的座標 → 停在物體前面、面向它。

三顆相機（2026-12-08）：前、左、右三顆都拍（彩色＋深度）、都給偵測模型看。拍照一顆一顆來，拍下一顆時同時偵測上一顆。
前方有候選就用前方，沒有才用左右裡分數最高的；剩好幾個候選時只在選定那顆請 VLM 挑。每顆相機各用自己的深度和
安裝位置算，所以左右相機看到的東西，座標、停車點、導航都跟前方一樣。不三顆同時拍：深度圖很大，同時傳會擠住車子的
TF（見 _find_with_cameras）。只有偵測模型（DetectorLocator）會找左右；只用 VLM 的備用模式、預設相機不是三顆之一
（例如 Orbbec）時只看那一顆。

    uv run python -m robot.object_nav "紙箱"            # 只算座標、存圖，車子不動
    uv run python -m robot.object_nav --go "紙箱"       # 算完直接送 Nav2 走過去
    uv run python -m robot.object_nav --url ws://127.0.0.1:9090 --go "red box"   # 假 Perceptor

分層（跟 recovery_agent 一樣：模型提出，確定性程式驗證）：
  框物體（兩種，設定檔 object_nav.detector.enabled 選）：
    偵測模型（預設）：Grounding DINO 服務（detector/detect_server.py）列出所有候選框 → 這裡用規則和深度
      篩掉不合理的（標籤不對、框太大、沒深度、太遠、說「地上的」卻離地太高）→ 剩一個就用；
      剩好幾個才請 VLM（CandidatePicker）看編號圖挑一個。VLM 框座標很不準（2026-11-27 框到旁邊 80 px
      的地板），DINO 框得準（差 1～2 px）但不知道要哪一個，所以分工。
    只用 VLM：ObjectLocator（NOOA Predict）直接回答框，偵測服務連不到時的備用。
  System 1  這裡的確定性程式：
              ① 車子停著時拍一組彩色、深度、CameraInfo，並記下拍照當下的位置（前後比對，動了就不算）
              ② 框 → 深度圖上的對應區域（兩個鏡頭內參不同、左右差 2.4 cm，要換算）→ 框中央深度的中位數
              ③ 像素 + 深度 → 相機座標 → 車子座標 → map（robot/geometry.py）
              ④ 檢查：看得到、深度夠、距離和高度合理、停車點在允許範圍內
              ⑤ 停車點：物體周圍找車身放得下（global costmap）、Nav2 算得出路的點，面向物體（robot/parking.py）
                 → Ros2Backend.navigate_pose（Nav2 自己避障）
  System 0  Nav2。

深度量到的是物體「朝向相機那一面」，所以 standoff 是從物體表面算起。
物體在 map 的位置是用拍照當下的定位算的：定位不健康就不做（跟送導航目標同一套檢查）。
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")  # 172.17.5.206:8080 不需要金鑰

from pydantic import BaseModel, Field

from nooa import Agent, Image, strategy
from nooa.strategies import PredictStrategy

from robot.backend import RobotError
from robot.paths import project_path
from robot.model_call import model_call
from robot.parking import choose_parking
from robot.geometry import (CameraIntrinsics, CameraMount, Pose2D, base_pose_to_map, base_to_map,
                            optical_to_base, pixel_to_optical, robust_depth, standoff_goal)

DEFAULTS = {"standoff_m": 0.6, "min_range_m": 0.4, "max_range_m": 5.0, "min_height_m": -0.3,
            "max_height_m": 2.5, "min_box_px": 8, "locate_timeout_s": 60, "capture_timeout_s": 8,
            "image_dir": "runs/object_images",
            "detector": {"enabled": False, "url": "", "threshold": 0.25, "timeout_s": 10, "max_area_frac": 0.4,
                         "floor_max_height_m": 0.5, "pick_timeout_s": 40}}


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


# ── 偵測模型 + 挑選 ──────────────────────────────────────────────
class ParsedQuery(BaseModel):
    noun: str = Field(description="Short English noun phrase for an object detector, with color or other "
                                  "visual attributes but WITHOUT location words, e.g. 'blue water bottle'.")
    on_floor: bool = Field(description="True if the request says the object is on the floor / ground.")


class QueryParser(Agent):
    """You turn an operator's description of an object into a query for an object detector."""

    @strategy(PredictStrategy())
    async def parse(self, request: str) -> ParsedQuery:
        """`request` may be in Chinese or English (e.g. '地上的藍色水壺'). Return the English noun phrase and
        whether it must be on the floor."""
        ...


_FLOOR = re.compile(r"\b(?:that is |which is |lying |standing )?(?:on|at) the (?:floor|ground)\b", re.I)


async def parse_query(text: str, llm) -> ParsedQuery:
    """英文就自己拆（不用花一次模型呼叫）；有中文才問模型翻譯。位置詞不能給 DINO：
    'water bottle on the floor' 會讓它把整片地板也框出來，而且分數最高。"""
    if text.isascii():
        on_floor = bool(_FLOOR.search(text))
        noun = _FLOOR.sub("", text).strip(" .,")
        return ParsedQuery(noun=noun or text, on_floor=on_floor)
    if llm is None:
        raise RobotError(f"Describe the object in English for the detector (got {text!r}).")
    return await QueryParser(llm=llm).parse(text)


class Pick(BaseModel):
    index: int | None = Field(description="Number of the box that is the requested object, or null if none is.")
    reason: str


class CandidatePicker(Agent):
    """You choose which detected object a robot operator means."""

    @strategy(PredictStrategy())
    async def pick(self, image: Image, request: str, candidates: list[dict]) -> Pick:
        """`image` is a photo from one of the robot's cameras (front, left or right) with numbered boxes drawn
        on it. `candidates` lists each box's number, detector label and score, distance from the robot and
        height above the floor (meters), and `position_in_photo` (where the box's center is, left to right in
        the photo; for the front camera the photo's left is the robot's left).
        Use `position_in_photo` for left / right / middle in `request`.
        Return the number of the box that best matches `request`, or null if none of them is it."""
        ...


def _side(box, width: int) -> str:
    """框中心在照片的左右位置，例如 'right edge (x = 97% of width)'。"""
    f = (box[0] + box[2]) / 2 / width
    name = ("left edge" if f < 0.15 else "left" if f < 0.4 else "middle" if f <= 0.6 else
            "right" if f <= 0.85 else "right edge")
    return f"{name} (x = {f:.0%} of width)"


class NotFound(RobotError):
    """這顆相機裡找不到（沒框到、框到的都不合理、VLM 說都不是）；可以換別顆相機再找。"""


def camera_label(backend, profile: str | None = None) -> str:
    """camera_profiles 的名字（zed_left）→ 給人和模型看的名字（left）；不在 cameras 裡的（Orbbec）叫 front。"""
    cams = backend.cfg.get("cameras") or {}
    profile = profile or (backend.cfg.get("camera") or {}).get("profile")
    return next((n for n, p in cams.items() if p == profile), "front")


def side_cameras(backend) -> list[str]:
    """預設相機以外、還可以找的相機（left、right）。預設相機不是 cameras 之一時沒有。"""
    cams = backend.cfg.get("cameras") or {}
    default = (backend.cfg.get("camera") or {}).get("profile")
    return [n for n, p in cams.items() if p != default] if default in cams.values() else []


def _post_json(url: str, obj: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class DetectorLocator:
    """偵測服務列候選框 → 規則 + 深度篩選 → 還剩多個才請 VLM 挑。"""

    def __init__(self, url: str, llm=None):
        self.url, self.llm = url.rstrip("/"), llm
        self.last: dict = {}                       # 最近一次的候選與篩選理由（存檔用）

    async def detect(self, image_path: Path, noun: str, threshold: float, timeout: float) -> dict:
        body = {"image_b64": base64.b64encode(Path(image_path).read_bytes()).decode(), "query": noun,
                "threshold": threshold}
        try:
            return await asyncio.to_thread(_post_json, self.url + "/detect", body, timeout)
        except Exception as e:
            raise RobotError(f"Object detector at {self.url} did not answer ({e!r}).") from e

    async def pick(self, image_path: Path, request: str, cands: list[dict], timeout: float) -> int | None:
        """回傳 cands 的索引；沒有模型、模型掛掉或逾時就回傳分數最高的（cands 已依分數排序）。"""
        if self.llm is None:
            return 0
        drawn = Path(image_path).with_name(Path(image_path).stem + "_cands.jpg")
        try:
            from PIL import Image as PImage, ImageDraw, ImageFont
            im = PImage.open(image_path).convert("RGB")
            d = ImageDraw.Draw(im)
            # 編號要大：預設字約 10 px，1920 寬的照片縮給模型看時讀不到（2026-12-01 右邊的紙箱挑成左邊的）
            fs = max(16, im.width // 25)
            try:
                font = ImageFont.load_default(size=fs)
            except TypeError:                          # 舊 Pillow 沒有 size
                font = ImageFont.load_default()
            for i, c in enumerate(cands, 1):
                x1, y1, x2, y2 = [round(v) for v in c["box"]]
                d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=max(3, im.width // 300))
                tx = min(max(0, x1), im.width - fs)
                ty = y1 - fs - 8 if y1 - fs - 8 >= 0 else y1 + 4
                d.rectangle([tx, ty, tx + fs * 0.8 * len(str(i)) + 8, ty + fs + 6], fill=(255, 0, 0))
                d.text((tx + 4, ty), str(i), fill=(255, 255, 255), font=font)
            im.save(drawn)
            info = [{"number": i, "label": c["label"], "score": c["score"], "distance_m": c["distance_m"],
                     "height_m": c["height_m"], "position_in_photo": _side(c["box"], im.width)}
                    for i, c in enumerate(cands, 1)]
            p = await model_call(CandidatePicker(llm=self.llm).pick(Image.from_file(str(drawn)), request, info),
                                 timeout)
        except Exception as e:
            self.last["pick"] = f"picker failed ({e!r}); using the highest score"
            return 0
        self.last["pick"] = p.model_dump()
        if p.index is None:
            return None
        if not 1 <= p.index <= len(cands):
            self.last["pick"]["note"] = "index out of range; using the highest score"
            return 0
        return p.index - 1

    async def candidates(self, cap: dict, target: str, backend, cfg: dict, log=print, q=None) -> dict:
        """偵測 + 規則/深度篩選，不問 VLM、不碰 self.last（三顆相機同時跑）。
        回傳 {"query", "kept", "rejected"}；kept 每個帶 fix（存檔前用 _public 拿掉）。q：parse_query 的結果，None 就在這裡解析。"""
        dc = {**DEFAULTS["detector"], **cfg.get("detector", {})}
        q = q or await parse_query(target, self.llm)
        cam = cap.get("camera_name", "front")
        resp = await self.detect(cap["color_path"], q.noun, dc["threshold"], dc["timeout_s"])
        log(f"[object] {cam} 相機偵測「{q.noun}」{'（地上）' if q.on_floor else ''}：{len(resp['boxes'])} 個框"
            f"（{resp.get('ms')} ms）")
        words = set(q.noun.lower().split())
        area = resp["width"] * resp["height"]
        kept, rejected = [], []
        for b in resp["boxes"]:
            x1, y1, x2, y2 = b["box"]
            why = None
            if not words & set(str(b["label"]).lower().split()):
                why = f"label '{b['label']}' is not the object"
            elif (x2 - x1) * (y2 - y1) > dc["max_area_frac"] * area:
                why = "box covers too much of the image"
            else:
                try:
                    fix = locate_in_map(cap, target, Target(found=True, bbox=b["box"], reason=b["label"]),
                                        backend, cfg)
                except RobotError as e:
                    why = str(e)
                else:
                    if q.on_floor and fix.object_base[2] > dc["floor_max_height_m"]:
                        why = f"{fix.object_base[2]:.2f} m above the floor, but it should be on the floor"
            if why:
                rejected.append({**b, "why": why})
            else:
                kept.append({**b, "fix": fix, "distance_m": round(math.hypot(*fix.object_base[:2]), 2),
                             "height_m": round(fix.object_base[2], 2)})
        for r in rejected:
            log(f"[object]   ✗ {r['label']} {[round(v) for v in r['box']]} {r['score']}: {r['why']}")
        return {"query": q.model_dump(), "kept": kept, "rejected": rejected}

    async def choose(self, cap: dict, target: str, rec: dict, cfg: dict, log=print) -> "ObjectFix":
        """candidates() 的結果 → 選一個（剩好幾個才問 VLM）。沒有就丟 NotFound。rec 會變成 self.last（存檔用）。"""
        dc = {**DEFAULTS["detector"], **cfg.get("detector", {})}
        cam = cap.get("camera_name", "front")
        kept, rejected, q = rec["kept"], rec["rejected"], ParsedQuery(**rec["query"])
        self.last = _public(rec)
        if not kept:
            raise NotFound(_nothing_kept(target, q.noun, cam, rejected))
        i = 0 if len(kept) == 1 else await self.pick(cap["color_path"], target, kept, dc["pick_timeout_s"])
        if i is None:
            raise NotFound(f"None of the {len(kept)} candidates the {cam} camera saw is '{target}': "
                           f"{self.last['pick'].get('reason')}")
        c = kept[i]
        log(f"[object]   ✓ 選 {c['label']} {[round(v) for v in c['box']]} {c['score']}，"
            f"{c['distance_m']} m、離地 {c['height_m']} m" + (f"（{len(kept)} 個候選，VLM 挑）" if len(kept) > 1 else ""))
        fix = c["fix"]
        fix.score = c["score"]
        fix.reason = f"detector {c['label']} {c['score']}" + (f"; picked: {self.last['pick']}" if len(kept) > 1 else "")
        return fix

    async def find(self, cap: dict, target: str, backend, cfg: dict, log=print, q=None) -> "ObjectFix":
        """一顆相機：candidates + choose。"""
        rec = await self.candidates(cap, target, backend, cfg, log, q)
        return await self.choose(cap, target, rec, cfg, log)


def _nothing_kept(target: str, noun: str, cam: str, rejected: list) -> str:
    return (f"Cannot find '{target}' ({noun}) in the {cam} camera: "
            + ("; ".join(f"{r['label']}: {r['why']}" for r in rejected) or "nothing detected"))


def _public(rec: dict) -> dict:
    """candidates() 的結果去掉 ObjectFix，才能存 JSON、送網頁。"""
    return {**rec, "kept": [{k: v for k, v in c.items() if k != "fix"} for c in rec["kept"]]}


def load_capture(meta_path: str | Path) -> dict:
    """讀回 capture_rgbd 存的一組（*_rgbd.json），格式跟 capture_rgbd 的回傳值一樣，用來離線重跑。"""
    import array
    m = Path(meta_path)
    meta = json.loads(m.read_text())
    arr = array.array(meta["typecode"])
    arr.frombytes((m.parent / meta["depth"]).read_bytes())
    return {"color_path": m.parent / meta["color"], "color_info": meta["color_info"],
            "depth_info": meta["depth_info"], "robot": meta["robot"],
            "depth": {"data": arr, "width": meta["width"], "height": meta["height"], "scale": meta["scale"]}}


def make_locator(cfg: dict, llm):
    """設定檔有開偵測服務就用它，否則只用 VLM（NOOA_DETECTOR_URL 環境變數可覆寫，例如 MIC 本機用 127.0.0.1:8095）。"""
    dc = {**DEFAULTS["detector"], **cfg.get("object_nav", {}).get("detector", {})}
    url = os.environ.get("NOOA_DETECTOR_URL") or dc["url"]
    return DetectorLocator(url, llm) if dc["enabled"] and url else LlmLocator(llm)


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
    camera: str = "front"                        # 哪一顆相機看到的（front / left / right）
    score: float | None = None                   # 偵測模型的分數（兩顆都找到時比這個）

    def summary(self) -> dict:
        return {"target": self.target, "bbox": [round(v) for v in self.bbox], "depth_m": round(self.depth_m, 2),
                "object_base": [round(v, 2) for v in self.object_base],
                "object_map": [round(v, 2) for v in self.object_map],
                "goal": {"x": round(self.goal.x, 2), "y": round(self.goal.y, 2), "yaw_deg": round(self.goal.yaw_deg, 1)},
                "robot": {"x": round(self.robot.x, 2), "y": round(self.robot.y, 2),
                          "yaw_deg": round(self.robot.yaw_deg, 1)},
                "image": str(self.image), "reason": self.reason, "camera": self.camera}


def _camera_cfg(backend, cap: dict) -> dict:
    """拍這組照片的那顆相機的設定；舊的 cap（load_capture、沒有 camera）用預設那顆。"""
    if cap.get("camera") and hasattr(backend, "camera_profile"):
        return backend.camera_profile(cap["camera"])
    return backend.cfg["camera"]


def _mount(backend, cam: dict, frame_key: str, fallback_key: str) -> CameraMount:
    tf = backend.static_transform(cam["base_frame"], cam[frame_key])
    if tf is not None:
        return CameraMount.from_transform(tf)
    if fallback_key in cam:
        return CameraMount.level(*cam[fallback_key])
    raise RobotError(f"No /tf_static from {cam['base_frame']} to {cam[frame_key]} and no {fallback_key} "
                     "in perceptor.yaml; cannot place the camera on the robot.")


def locate_in_map(cap: dict, target: str, t: Target, backend, cfg: dict) -> ObjectFix:
    """模型的框 + 這組照片 → 物體位置與停車點。任何一項不合理就丟 RobotError（原因會給人看）。"""
    name = cap.get("camera_name") or camera_label(backend, cap.get("camera"))
    if not t.found or not t.bbox:
        raise RobotError(f"Cannot see '{target}' in the {name} camera: {t.reason}")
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

    cam = _camera_cfg(backend, cap)
    cm, dm = _mount(backend, cam, "color_frame", "color_mount"), _mount(backend, cam, "depth_frame", "depth_mount")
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
                     cap["color_path"], t.reason, camera=name)


# 網頁 UI（frontend/）訂閱：每次找物體（成功或失敗）都呼叫 fn(dict)：照片、所有候選框、選中的框
OBSERVERS: list = []


def _notify(rec: dict, cap: dict) -> None:
    c = cap.get("color_info") or {}
    ev = {"source": "dino", "camera": cap.get("camera_name", "front"), "image": rec.get("image"),
          "width": c.get("width"), "height": c.get("height"),
          "target": rec.get("target"), "chosen": rec.get("bbox"), "error": rec.get("error"),
          "depth_m": rec.get("depth_m"),
          "candidates": [{"box": k.get("box"), "score": k.get("score"), "label": k.get("label"),
                          "distance_m": k.get("distance_m")}
                         for k in ((rec.get("detector") or {}).get("kept") or [])]}
    for fn in OBSERVERS:
        try:
            fn(ev)
        except Exception:
            pass


def _save(fix: ObjectFix | None, cap: dict, target: str, t: Target | None, error: str | None,
          detector: dict | None = None, notify: bool = True) -> None:
    """每次都留下照片旁邊的 JSON（和畫好框的圖，有 Pillow 時），事後查為什麼走錯／沒走。"""
    p = Path(cap["color_path"])
    rec = fix.summary() if fix else {"target": target, "image": str(p), "camera": cap.get("camera_name", "front"),
                                     "model": t.model_dump() if t else None}
    rec["error"] = error
    if detector:
        rec["detector"] = detector
    if notify:
        _notify(rec, cap)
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


async def _capture(backend, cfg: dict, log, camera: str | None = None) -> dict:
    """一顆相機（None = 預設那顆）拍一組彩色＋深度；cap["camera_name"] 是 front / left / right。"""
    kw = {"camera": camera} if camera else {}
    cap = await backend.capture_rgbd(project_path(cfg["image_dir"]), timeout=cfg["capture_timeout_s"], **kw)
    cap["camera_name"] = camera or camera_label(backend, cap.get("camera"))
    log(f"[object] 拍照（{cap['camera_name']} 相機）：{cap['color_path']}，車子在 ({cap['robot']['x']:.2f}, "
        f"{cap['robot']['y']:.2f}, {cap['robot']['yaw']:.0f}°)")
    return cap


async def _capture_and_find(backend, locator, target: str, cfg: dict, log):
    """只有一顆相機（只用 VLM、預設相機不是三顆之一）：拍一組、找 target。回傳 (cap, Target, ObjectFix)。"""
    cap = await _capture(backend, cfg, log)
    t = fix = None
    extra = lambda: getattr(locator, "last", None)
    try:
        if hasattr(locator, "find"):                      # 偵測模型 + 篩選 + 挑選
            fix = await locator.find(cap, target, backend, cfg, log)
            t = Target(found=True, bbox=list(fix.bbox), reason=fix.reason)
        else:                                             # 只用 VLM 框
            c = cap["color_info"]
            try:
                t = await model_call(locator.locate(cap["color_path"], target, c["width"], c["height"]),
                                     cfg["locate_timeout_s"])
            except asyncio.TimeoutError as e:
                raise RobotError(f"The model did not answer within {cfg['locate_timeout_s']} s.") from e
            log(f"[object] 模型：found={t.found} bbox={t.bbox}（{t.reason}）")
            fix = locate_in_map(cap, target, t, backend, cfg)
    except RobotError as e:
        _save(None, cap, target, t, str(e), extra())
        raise
    cap["detector"] = extra()
    return cap, t, fix


async def _find_with_cameras(backend, locator, target: str, cfg: dict, log, sides: list[str]):
    """三顆都拍（彩色＋深度）、都偵測和篩選：一顆一顆拍，拍下一顆時同時偵測上一顆。
    前方有候選就用前方，沒有才用左右裡分數最高的；剩好幾個候選時只在選定那顆請 VLM 挑，VLM 說都不是就換下一顆。
    都沒有就丟 NotFound，說每一顆為什麼沒有。
    不三顆同時拍：三張 1920x1200 深度圖同時經 WiFi 傳，車子位置（TF）會被擠住 2 s 以上，拍照前後的位置檢查就過不了；
    同時拍也沒有比較快，三張在 2.8–3.9 s 才到齊，一顆一顆約 1.0–1.5 s 一張（2026-12-08 真車實測）。"""
    q = await parse_query(target, locator.llm)            # 三顆共用，只解析一次
    front = camera_label(backend)
    why, caps = {}, []

    async def detect(cap):
        name = cap["camera_name"]
        try:
            cap["detector"] = await locator.candidates(cap, target, backend, cfg, log, q)
        except RobotError as e:                           # 偵測服務沒回應之類的
            why[name] = str(e)
            return
        if not cap["detector"]["kept"]:
            why[name] = _nothing_kept(target, q.noun, name, cap["detector"]["rejected"])

    async def look(cams):
        """一顆一顆拍，拍下一顆時偵測上一顆。回傳有候選的，分數高的在前。"""
        mine, tasks = [], []
        try:
            for cam in cams:
                try:
                    cap = await _capture(backend, cfg, log, None if cam == front else cam)
                except RobotError as e:
                    why[cam] = f"no photo ({e})"
                    continue
                mine.append(cap)
                tasks.append(asyncio.create_task(detect(cap)))
            await asyncio.gather(*tasks)
        finally:
            for t in tasks:
                t.cancel()
        caps.extend(mine)
        return sorted((c for c in mine if c["camera_name"] not in why),
                      key=lambda c: -max(k["score"] for k in c["detector"]["kept"]))

    async def choose(usable):
        for cap in usable:
            try:
                fix = await locator.choose(cap, target, cap["detector"], cfg, log)
            except NotFound as e:
                why[cap["camera_name"]], fix = str(e), None
            cap["detector"] = locator.last                # 去掉 ObjectFix、加上 VLM 挑選的結果
            if fix:
                return cap, Target(found=True, bbox=list(fix.bbox), reason=fix.reason), fix
        return None

    usable = await look([front] + sides)
    usable.sort(key=lambda c: c["camera_name"] != front)  # 前方優先；左右照分數（look 已排好）
    log(f"[object] 有候選的相機：{[c['camera_name'] for c in usable] or '沒有'}")
    winner = await choose(usable)
    for cap in caps:                                      # 沒選上的每一顆也留 JSON，事後查；不通知網頁
        if winner and cap is winner[0] or not winner and cap is caps[0]:
            continue
        name = cap["camera_name"]
        why.setdefault(name, f"not used: the {winner[2].camera} camera found it" if winner else "?")
        det = _public(cap["detector"]) if cap.get("detector") else None
        _save(None, cap, target, None, why[name], det, notify=False)
    if winner:
        return winner
    msg = (f"Cannot find '{target}' ({q.noun}) with the {', '.join([front] + sides[:-1])} or {sides[-1]} cameras: "
           + "; ".join(f"{k}: {why[k]}" for k in [front] + sides if k in why))
    if caps:                                              # 網頁顯示第一張（通常是前方）和整段原因
        det = _public(caps[0]["detector"]) if caps[0].get("detector") else None
        _save(None, caps[0], target, None, msg, det)
    raise NotFound(msg)


async def go_to_object(backend, locator, target: str, go: bool = True, log=print) -> ObjectFix:
    """三顆相機一起找 target（前方優先），算出停車點；go=True 就送 Nav2 走過去。找不到或不合理就丟 RobotError，車子不動。"""
    cfg = {**DEFAULTS, **backend.cfg.get("object_nav", {})}
    await backend.wait_localization_settled()   # 物體座標是用現在的定位算的
    sides = side_cameras(backend) if hasattr(locator, "candidates") else []
    if sides:
        cap, t, fix = await _find_with_cameras(backend, locator, target, cfg, log, sides)
    else:
        cap, t, fix = await _capture_and_find(backend, locator, target, cfg, log)
    extra = lambda: cap.get("detector")
    s = fix.summary()
    log(f"[object] {target}：深度 {s['depth_m']} m，車子座標 {s['object_base']}，map {s['object_map']}；"
        f"正前方停車點 {s['goal']}")
    pk = cfg.get("parking", {})
    if pk.get("enabled", True) and hasattr(backend, "costmap"):
        # 正前方那個點常常在桌子、架子上（2026-11-27 黃色杯子）：改在物體周圍找停得下、開得到的點
        try:
            fix.goal, _ = await choose_parking(backend, target, fix.object_map, fix.robot, cfg["standoff_m"],
                                               pk, log)
        except RobotError as e:
            _save(fix, cap, target, t, str(e), extra())
            raise RobotError(f"Found '{target}' at map ({s['object_map'][0]}, {s['object_map'][1]}), "
                             f"{s['depth_m']} m away, but: {e}") from e
    _save(fix, cap, target, t, None, extra())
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
                fix = await go_to_object(robot, make_locator(robot.cfg, llm), target, go=go)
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

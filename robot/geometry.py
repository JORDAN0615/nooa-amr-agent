"""像素 + 深度 → map 座標 → 停車點。純數學，不碰 ROS、不碰 LLM，可以單獨測試。

流程：
  ① pixel_to_optical   像素 (u, v) + 深度 Z → 相機 optical 座標（x 右、y 下、z 前）
  ② optical_to_base    相機座標 → 車子 base_link（x 前、y 左、z 上），用相機安裝位置 + 旋轉
  ③ base_to_map        車子座標 → map，用拍照當下 cuVSLAM 給的車子位置
  ④ standoff_goal      物體前方 N 公尺、面向物體的停車點

相機安裝位置（CameraMount）就是 TF 的 base_link → camera_optical_frame，
可以從 /tf_static 讀到；水平朝前裝的相機可以直接用 CameraMount.level(x, y, z)。
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass


# ── 資料 ────────────────────────────────────────────────────────
@dataclass(frozen=True)
class CameraIntrinsics:
    """來自 sensor_msgs/CameraInfo 的 K 矩陣：K = [fx 0 cx; 0 fy cy; 0 0 1]。"""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_camera_info(cls, msg: dict) -> "CameraIntrinsics":
        k = msg["k"]
        return cls(fx=k[0], fy=k[4], cx=k[2], cy=k[5], width=msg["width"], height=msg["height"])


@dataclass(frozen=True)
class CameraMount:
    """base_link → camera_optical_frame 的 TF：平移（公尺）+ 旋轉（四元數 x, y, z, w）。"""
    x: float
    y: float
    z: float
    qx: float
    qy: float
    qz: float
    qw: float

    @classmethod
    def level(cls, x: float, y: float, z: float, pitch_down_deg: float = 0.0, yaw_deg: float = 0.0) -> "CameraMount":
        """水平（可往下傾 pitch_down_deg 度）、朝 yaw_deg 方向（0 = 車頭，90 = 車子左邊）的相機。
        optical 軸 → base 軸的標準旋轉是 (-0.5, 0.5, -0.5, 0.5)，再加上往下傾的角度，最後整個轉到 yaw。"""
        optical = (-0.5, 0.5, -0.5, 0.5)
        h = math.radians(pitch_down_deg) / 2
        pitch = (0.0, math.sin(h), 0.0, math.cos(h))      # 繞 base 的 y 軸往下轉
        w = math.radians(yaw_deg) / 2
        yaw = (0.0, 0.0, math.sin(w), math.cos(w))         # 繞 base 的 z 軸轉向
        qx, qy, qz, qw = _quat_mul(yaw, _quat_mul(pitch, optical))
        return cls(x, y, z, qx, qy, qz, qw)

    @classmethod
    def from_transform(cls, tf: dict) -> "CameraMount":
        """從 geometry_msgs/Transform（/tf_static 裡的 transform 欄位）建立。"""
        t, r = tf["translation"], tf["rotation"]
        return cls(t["x"], t["y"], t["z"], r["x"], r["y"], r["z"], r["w"])


@dataclass(frozen=True)
class Pose2D:
    """平面上的位姿：x, y（公尺），yaw（弧度，0 = +x，逆時針為正）。"""
    x: float
    y: float
    yaw: float

    @property
    def yaw_deg(self) -> float:
        return math.degrees(self.yaw)


# ── ① 像素 → 相機座標 ────────────────────────────────────────────
def pixel_to_optical(u: float, v: float, depth: float, K: CameraIntrinsics) -> tuple[float, float, float]:
    """針孔相機模型：相似三角形。回傳 optical frame 的 (x 右, y 下, z 前)。"""
    if not (depth > 0 and math.isfinite(depth)):
        raise ValueError(f"Invalid depth {depth!r}.")
    return (u - K.cx) * depth / K.fx, (v - K.cy) * depth / K.fy, depth


def scale_pixel(u: float, v: float, from_size: tuple[int, int], to_size: tuple[int, int]) -> tuple[float, float]:
    """VLM 看的是縮放過的圖時，把它回傳的像素換回原始解析度。size = (width, height)。"""
    return u * to_size[0] / from_size[0], v * to_size[1] / from_size[1]


def robust_depth(depth_image: list[list[float]], bbox: tuple[float, float, float, float],
                 center_fraction: float = 0.4) -> float:
    """取框中央區域的有效深度中位數。深度圖常有 0 / NaN 的破洞，邊緣也會混到背景。
    depth_image[row][col]，單位公尺；bbox = (x1, y1, x2, y2) 像素。"""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) * center_fraction / 2, (y2 - y1) * center_fraction / 2
    h, w = len(depth_image), len(depth_image[0])
    r0, r1 = max(0, int(cy - hh)), min(h, int(cy + hh) + 1)
    c0, c1 = max(0, int(cx - hw)), min(w, int(cx + hw) + 1)
    vals = [d for row in depth_image[r0:r1] for d in row[c0:c1] if d > 0 and math.isfinite(d)]
    if len(vals) < 5:
        raise ValueError(f"Too few valid depth pixels in the box center ({len(vals)}).")
    return statistics.median(vals)


# ── ② 相機 → 車子 ────────────────────────────────────────────────
def optical_to_base(p: tuple[float, float, float], mount: CameraMount) -> tuple[float, float, float]:
    """套用 base_link → camera_optical_frame 的 TF：先旋轉，再平移。回傳 (前, 左, 上)。"""
    rx, ry, rz = _rotate(p, (mount.qx, mount.qy, mount.qz, mount.qw))
    return mount.x + rx, mount.y + ry, mount.z + rz


# ── ③ 車子 → 地圖 ────────────────────────────────────────────────
def base_to_map(forward: float, left: float, robot: Pose2D) -> tuple[float, float]:
    """2D 旋轉 + 平移。robot = 拍照當下車子在 map 的位姿。"""
    c, s = math.cos(robot.yaw), math.sin(robot.yaw)
    return robot.x + c * forward - s * left, robot.y + s * forward + c * left


# ── ④ 停車點 ────────────────────────────────────────────────────
def standoff_goal(forward: float, left: float, distance: float = 0.6) -> Pose2D:
    """物體在車子座標 (forward, left)；回傳「沿連線往回退 distance、面向物體」的車子座標位姿。"""
    d = math.hypot(forward, left)
    if d <= distance:
        raise ValueError(f"Object is only {d:.2f} m away; already within {distance} m.")
    return Pose2D(forward - distance * forward / d, left - distance * left / d, math.atan2(left, forward))


def base_pose_to_map(goal: Pose2D, robot: Pose2D) -> Pose2D:
    x, y = base_to_map(goal.x, goal.y, robot)
    return Pose2D(x, y, _wrap(robot.yaw + goal.yaw))


# ── 全部串起來 ──────────────────────────────────────────────────
@dataclass(frozen=True)
class ObjectGoal:
    object_base: tuple[float, float, float]   # 物體在車子座標 (前, 左, 上)
    object_map: tuple[float, float]           # 物體在 map
    goal_map: Pose2D                          # 要送給 Nav2 的停車點（map frame）
    depth: float


def pixel_to_map_goal(bbox: tuple[float, float, float, float], depth_image: list[list[float]],
                      K: CameraIntrinsics, mount: CameraMount, robot: Pose2D,
                      standoff_m: float = 0.6) -> ObjectGoal:
    """VLM 的框（已換回原始解析度）→ map 上的停車點。robot 必須是拍照當下的位姿。"""
    depth = robust_depth(depth_image, bbox)
    u, v = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    fwd, left, up = optical_to_base(pixel_to_optical(u, v, depth, K), mount)
    goal = base_pose_to_map(standoff_goal(fwd, left, standoff_m), robot)
    return ObjectGoal((fwd, left, up), base_to_map(fwd, left, robot), goal, depth)


# ── 四元數小工具 ─────────────────────────────────────────────────
def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def _rotate(p, q):
    qx, qy, qz, qw = q
    x, y, z, _ = _quat_mul(_quat_mul(q, (p[0], p[1], p[2], 0.0)), (-qx, -qy, -qz, qw))
    return x, y, z


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))

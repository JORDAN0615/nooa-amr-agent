"""網頁 UI 的小地圖資料：靜態地圖（/map）、Nav2 規劃的路線（/plan）、這條路線現在該不該畫。

規則（2026-12-15 Jordan）：每次有新的導航目標就出現新路線；到站（成功、失敗、取消）路線就消失，
下一站出發再出現。Nav2 導航結束時不會發一條空的 /plan 把舊的蓋掉（Foxglove 上舊路線會一直掛著），
所以這裡看 /navigate_to_pose/_action/status：有目標在跑（ACCEPTED / EXECUTING）才給路線，
換了新目標就把上一個目標的路線清掉，等新目標的第一條 /plan。
"""
from __future__ import annotations

import io
import math
import time

import numpy as np

ACTIVE = (1, 2)                    # action_msgs/GoalStatus：ACCEPTED、EXECUTING
UNKNOWN, FREE, OCC = 0, 1, 2
# 小地圖配色（RGB）：沒掃到的地方、可以走的地面、牆和障礙物、1 m 格線
COLORS = np.array([(20, 24, 30), (62, 70, 78), (182, 190, 196)], np.uint8)
GRID_RGB = (74, 82, 90)


def grid_cells(msg: dict) -> np.ndarray:
    """nav_msgs/OccupancyGrid → (高, 寬) 的 UNKNOWN／FREE／OCC，第 0 列是 map 的 y 最小那一排（跟 ROS 一樣）。"""
    info = msg["info"]
    d = np.asarray(msg["data"], np.int16).reshape(info["height"], info["width"])
    out = np.full(d.shape, FREE, np.uint8)
    out[d < 0] = UNKNOWN
    out[d >= 65] = OCC                                      # map_server 的 occupied_thresh 0.65
    return out


def map_png(msg: dict, px_per_cell: int = 2) -> bytes:
    """OccupancyGrid 畫成 PNG（上 = map +y），每格 px_per_cell 像素，地面加 1 m 格線。"""
    from PIL import Image
    cells = grid_cells(msg)[::-1]                           # 影像第 0 列 = map 的 y 最大
    rgb = COLORS[cells].repeat(px_per_cell, 0).repeat(px_per_cell, 1)
    res = msg["info"]["resolution"]
    step = max(1, round(1.0 / res)) * px_per_cell           # 1 m 幾個像素
    free = (cells == FREE).repeat(px_per_cell, 0).repeat(px_per_cell, 1)
    h, w = free.shape
    ox, oy = _origin(msg)
    # 格線對齊整數公尺：第一條線在 map x = ceil(ox)、y = floor(oy + 高)
    x0 = round((math.ceil(ox) - ox) / res * px_per_cell) % step
    y0 = round((oy + h / px_per_cell * res - math.floor(oy + h / px_per_cell * res)) / res * px_per_cell) % step
    line = np.zeros((h, w), bool)
    line[:, x0::step] = True
    line[y0::step, :] = True
    rgb[line & free] = GRID_RGB
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG", optimize=True)
    return buf.getvalue()


def _origin(msg: dict) -> tuple[float, float]:
    p = msg["info"]["origin"]["position"]
    return float(p["x"]), float(p["y"])


def thin(points: list[tuple[float, float]], max_points: int) -> list[tuple[float, float]]:
    """路線點太多就均勻抽樣，一定保留最後一點（終點）。"""
    if len(points) <= max_points:
        return points
    k = math.ceil(len(points) / (max_points - 1))
    out = points[::k]
    if out[-1] != points[-1]:
        out.append(points[-1])
    return out


class MinimapFeed:
    """掛在一條 rosbridge 連線上（RosbridgeClient）。attach() 訂閱 /map、/plan 和導航狀態；snapshot() 給網頁用。"""

    def __init__(self, ros, nav_status_topic: str, map_topic: str = "/map", plan_topic: str = "/plan",
                 max_points: int = 150):
        self.ros, self.status_topic = ros, nav_status_topic
        self.map_topic, self.plan_topic, self.max_points = map_topic, plan_topic, max_points
        self.map_msg: dict | None = None
        self.map_v = 0                               # 地圖換了（例如換樓層）就 +1，網頁看到新版本才重新下載
        self._png: bytes | None = None
        self.goal_key: tuple | None = None           # 現在在跑的導航目標
        self.path: list[tuple[float, float]] | None = None
        self.path_at = 0.0
        self.attached = False

    async def attach(self) -> None:
        if self.attached:
            return
        self.attached = True
        self.ros.on_message(self.map_topic, self._on_map)
        self.ros.on_message(self.plan_topic, self._on_plan)
        self.ros.on_message(self.status_topic, self._on_status)
        st = self.ros.latest(self.status_topic, max_age_s=1e9)
        if st is not None:
            self._on_status(st)
        await self.ros.subscribe(self.map_topic, "nav_msgs/msg/OccupancyGrid")       # map_server 是 latched
        await self.ros.subscribe(self.plan_topic, "nav_msgs/msg/Path", throttle_ms=300)
        await self.ros.subscribe(self.status_topic, "action_msgs/msg/GoalStatusArray")

    async def detach(self) -> None:
        """沒人開網頁：不收 /plan、/map（地圖留著，下次開網頁不用重抓）。"""
        if not self.attached:
            return
        self.attached = False
        self.ros.off_message(self.map_topic, self._on_map)
        self.ros.off_message(self.plan_topic, self._on_plan)
        self.ros.off_message(self.status_topic, self._on_status)
        await self.ros.unsubscribe(self.plan_topic)
        await self.ros.unsubscribe(self.map_topic)

    # ── callbacks ──
    def _on_map(self, msg: dict) -> None:
        old = self.map_msg
        if old is not None and old["info"] == msg["info"] and old["data"] == msg["data"]:
            return                                   # 同一張圖（重新訂閱又收到一次）
        self.map_msg, self._png = msg, None
        self.map_v += 1

    def _on_status(self, msg: dict) -> None:
        active = [s for s in msg.get("status_list", []) if s.get("status") in ACTIVE]
        if not active:
            self.goal_key, self.path = None, None    # 到站、失敗或取消：路線消失
            return
        newest = max(active, key=lambda s: (s["goal_info"]["stamp"]["sec"], s["goal_info"]["stamp"]["nanosec"]))
        key = tuple(newest["goal_info"]["goal_id"]["uuid"])
        if key != self.goal_key:                     # 新的目標：上一站的路線不能留
            self.goal_key, self.path = key, None

    def _on_plan(self, msg: dict) -> None:
        if self.goal_key is None:
            return                                   # 沒有目標在跑（例如只是 compute_path 試算）：不畫
        pts = [(round(p["pose"]["position"]["x"], 2), round(p["pose"]["position"]["y"], 2))
               for p in msg.get("poses", [])]
        self.path = thin(pts, self.max_points) if pts else None
        self.path_at = time.monotonic()

    # ── 給網頁 ──
    def map_meta(self) -> dict | None:
        if self.map_msg is None:
            return None
        info = self.map_msg["info"]
        ox, oy = _origin(self.map_msg)
        return {"v": self.map_v, "width": info["width"], "height": info["height"],
                "resolution": info["resolution"], "origin": [ox, oy]}

    def png(self) -> bytes | None:
        if self.map_msg is None:
            return None
        if self._png is None:
            self._png = map_png(self.map_msg)
        return self._png

    def snapshot(self, pose: dict | None) -> dict:
        """pose：Ros2Backend._pose()（x、y、yaw 度）或 None。路線只在有目標在跑時給；終點 = 路線最後一點。"""
        path = self.path if self.goal_key is not None else None
        return {"type": "minimap", "map": self.map_meta(),
                "pose": None if pose is None else
                {"x": round(pose["x"], 3), "y": round(pose["y"], 3), "yaw": round(pose["yaw"], 2)},
                "path": path, "goal": list(path[-1]) if path else None}


def map_goal(pose: dict | None, x, y, min_dist_m: float = 0.3) -> tuple[float, float, float]:
    """網頁展開的地圖上點了 (x, y)：回傳要送給 go_to_pose 的 (x, y, yaw 度)。
    車頭朝行進方向＝從車子現在的位置看向目標（2026-12-15 Jordan：方向統一，朝行進方向）。
    不能送就丟 ValueError（原因給操作員看）。"""
    try:
        x, y = float(x), float(y)
    except (TypeError, ValueError):
        raise ValueError("地圖目標的座標不是數字") from None
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("地圖目標的座標不是數字")
    if pose is None:
        raise ValueError("現在不知道車子在地圖上的位置，不能送目標")
    dx, dy = x - pose["x"], y - pose["y"]
    if math.hypot(dx, dy) < min_dist_m:
        raise ValueError(f"目標離車子不到 {min_dist_m:g} m，太近了；原地轉向請用打字下指令")
    return round(x, 2), round(y, 2), round(math.degrees(math.atan2(dy, dx)), 1)

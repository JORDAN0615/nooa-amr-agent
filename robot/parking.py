"""物體附近找一個車子停得下、開得到的停車點。

2026-11-27 黃色杯子在辦公桌上：舊做法「沿車子→物體連線往回退 0.6 m」把停車點放在桌子邊上
（離靜態地圖障礙物 5 cm），Nav2 規劃器連續 43 s 都說找不到路，車子一動也沒動。

做法（全部是確定性程式，模型不用看地圖）：
  1. 候選點：以物體為圓心，半徑 standoff_m 到 max_standoff_m，每隔 ring_step_m 一圈、每圈每隔 angle_step_deg 一個，
     車頭都朝向物體。
  2. 用 Nav2 的 global costmap（靜態地圖 + nvblox 即時障礙物 + inflation）檢查：車身外框（footprint，
     再往外加 margin_m）蓋到的格子，只要有障礙物（100）或未知（-1）就不要。跟 Nav2 Smac 規劃器的判斷一樣：
     外框不是圓形時，它只把外框碰到 lethal 當作撞。不能用 99（inscribed）：車上 inflation 0.25 m，
     辦公室走道扣掉那一圈只剩 0.4–0.7 m，車寬 0.65 m 會「哪裡都停不下」（2026-11-27 用真的 costmap 驗過）。
  3. 排序：圈越小越好；同一圈裡，越接近「原本從車子看過去的方向」越好（停在物體靠車子這一側，少繞路）。
  4. 依序請 Nav2 規劃器（/compute_path_to_pose，只算路、不開車）確認開得到，第一個算得出路的就用。
  5. 都不行：丟 RobotError，說清楚附近沒有能停的位置。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from robot.backend import RobotError
from robot.geometry import Pose2D

DEFAULTS = {"enabled": True, "max_standoff_m": 1.5, "ring_step_m": 0.1, "angle_step_deg": 15,
            "margin_m": 0.05, "blocked_cost": 100, "max_path_checks": 4, "path_check_timeout_s": 10,
            "costmap_timeout_s": 5,
            # 車上 /global_costmap/global_costmap 的 footprint 參數（m，base_link，前 +x、左 +y）
            "footprint": [[0.42, 0.325], [0.42, -0.325], [-0.42, -0.325], [-0.42, 0.325]]}


@dataclass
class Grid:
    """nav_msgs/OccupancyGrid：0 空、1–98 越來越接近障礙物、99 車子中心在這裡就會撞（inscribed）、
    100 障礙物、-1 未知。"""
    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float
    data: list

    @classmethod
    def from_msg(cls, msg: dict) -> "Grid":
        info = msg["info"]
        o = info["origin"]["position"]
        q = info["origin"].get("orientation", {"w": 1.0})
        if abs(q.get("z", 0.0)) > 1e-3:
            raise RobotError("The costmap origin is rotated; parking check does not support that.")
        return cls(info["width"], info["height"], info["resolution"], o["x"], o["y"], msg["data"])

    def cost(self, x: float, y: float) -> int:
        i, j = math.floor((x - self.origin_x) / self.resolution), math.floor((y - self.origin_y) / self.resolution)
        if not (0 <= i < self.width and 0 <= j < self.height):
            return -1
        return self.data[j * self.width + i]


def footprint_clear(grid: Grid, pose: Pose2D, footprint: list, margin: float, blocked_cost: int) -> bool:
    """車子停在 pose 時，外框（往外加 margin）蓋到的格子都沒有障礙物、也不是未知。"""
    xs = [p[0] for p in footprint]
    ys = [p[1] for p in footprint]
    x0, x1, y0, y1 = min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin
    step = grid.resolution / 2
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    nx, ny = int((x1 - x0) / step) + 1, int((y1 - y0) / step) + 1
    for a in range(nx + 1):
        fx = min(x0 + a * step, x1)
        for b in range(ny + 1):
            fy = min(y0 + b * step, y1)
            v = grid.cost(pose.x + c * fx - s * fy, pose.y + s * fx + c * fy)
            if v < 0 or v >= blocked_cost:
                return False
    return True


def candidates(obj: tuple[float, float], robot: tuple[float, float], standoff: float, cfg: dict) -> list[Pose2D]:
    """物體周圍一圈一圈的停車點，車頭朝向物體；最好的排前面。"""
    toward_robot = math.atan2(robot[1] - obj[1], robot[0] - obj[0])
    out = []
    n_rings = max(0, round((cfg["max_standoff_m"] - standoff) / cfg["ring_step_m"]))
    step = math.radians(cfg["angle_step_deg"])
    n_angles = max(1, round(2 * math.pi / step))
    for r_i in range(n_rings + 1):
        r = standoff + r_i * cfg["ring_step_m"]
        for k in range(n_angles):
            off = (k + 1) // 2 * step * (1 if k % 2 else -1)     # 0, +1, -1, +2, -2 …：離車子那側越近越前面
            a = toward_robot + off
            x, y = obj[0] + r * math.cos(a), obj[1] + r * math.sin(a)
            out.append(Pose2D(x, y, math.atan2(obj[1] - y, obj[0] - x)))
    return out


def free_candidates(grid: Grid, obj, robot, standoff: float, cfg: dict, bounds: dict | None = None) -> list[Pose2D]:
    ok = []
    for p in candidates(obj, robot, standoff, cfg):
        if bounds and not (bounds["x_min"] <= p.x <= bounds["x_max"] and bounds["y_min"] <= p.y <= bounds["y_max"]):
            continue
        if footprint_clear(grid, p, cfg["footprint"], cfg["margin_m"], cfg["blocked_cost"]):
            ok.append(p)
    return ok


def _spread(poses: list[Pose2D], n: int, min_sep: float = 0.25) -> list[Pose2D]:
    """挑 n 個彼此相隔 min_sep 以上的（同一處的鄰居規劃結果通常一樣，不用每個都問）。"""
    out: list[Pose2D] = []
    for p in poses:
        if all(math.dist((p.x, p.y), (q.x, q.y)) >= min_sep for q in out):
            out.append(p)
        if len(out) >= n:
            break
    return out


async def choose_parking(backend, target: str, obj: tuple[float, float], robot: Pose2D, standoff: float,
                         cfg: dict, log=print) -> tuple[Pose2D, str]:
    """回傳 (停車點, 說明)。costmap 拿不到時丟 RobotError（不盲目送一個可能在障礙物裡的點）。"""
    cfg = {**DEFAULTS, **(cfg or {})}
    try:
        grid = Grid.from_msg(await backend.costmap(cfg["costmap_timeout_s"]))
    except RobotError as e:
        raise RobotError(f"Cannot check where to park near '{target}': {e}") from e
    free = free_candidates(grid, obj, (robot.x, robot.y), standoff, cfg, backend.cfg.get("bounds"))
    if not free:
        raise RobotError(
            f"No place to park near '{target}': every spot {standoff:.1f}–{cfg['max_standoff_m']:.1f} m around it "
            "is blocked in the obstacle map (it is probably on a desk or shelf, or between furniture). "
            "The robot did not move.")
    tried = []
    for p in _spread(free, cfg["max_path_checks"]):
        ok, why = await backend.plan_ok(p.x, p.y, math.degrees(p.yaw), cfg["path_check_timeout_s"])
        d = math.dist((p.x, p.y), obj)
        if ok:
            log(f"[object] 停車點 ({p.x:.2f}, {p.y:.2f}, {math.degrees(p.yaw):.0f}°)：離物體 {d:.2f} m，"
                f"costmap 空、Nav2 算得出路（{len(free)} 個空位，試了 {len(tried) + 1} 個）")
            return p, f"{d:.2f} m from it"
        tried.append(f"({p.x:.2f}, {p.y:.2f}): {why}")
        log(f"[object]   停車點 ({p.x:.2f}, {p.y:.2f}) 規劃不出路：{why}")
    raise RobotError(f"No reachable place to park near '{target}': Nav2 could not plan a path to any of "
                     f"{len(tried)} free spots around it ({'; '.join(tried)}). The robot did not move.")

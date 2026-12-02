"""從 Nav2 global costmap 算出「沿著房間繞一圈」的路線（確定性程式，不用模型）。

做法：
  1. 以車子為中心、max_radius_m 內，從車子所在的空地往外淹（flood fill），得到「這個房間」能走到的範圍。
     costmap 的未知格（-1）和 >= lethal_cost 的格子都當成擋住。
  2. 離「擋住的格子」至少 clearance_m 才算安全。Nav2 costmap 的 >= 99（inscribed）已經包含車身半徑，
     所以 clearance_m 是車身以外再多留的餘裕。
  3. 從房間中心往外打 rays 條射線，每條取「最外面的安全格」→ 沿牆一圈的點。房間中間有桌子也沒關係：
     射線穿過桌子後繼續找，取的是靠牆那一側。
  4. 太近的點合併、幾乎直線的點拿掉，從離車子最近的點開始排，最後回到起點再多走 overlap 個點
     （繞回已經看過的地方，讓 cuVSLAM 建圖時可以 loop closure）。

模型只負責從畫面和俯視圖確認「這是對的房間、選哪一條」，不產生座標。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Grid:
    data: np.ndarray          # (h, w) int16，row 0 = origin 那一列（y 最小）
    res: float
    ox: float
    oy: float

    @classmethod
    def from_msg(cls, msg: dict) -> "Grid":
        info = msg["info"]
        w, h = int(info["width"]), int(info["height"])
        data = np.asarray(msg["data"], dtype=np.int16).reshape(h, w)
        o = info["origin"]["position"]
        return cls(data, float(info["resolution"]), float(o["x"]), float(o["y"]))

    def cell(self, x: float, y: float) -> tuple[int, int]:
        return int(math.floor((y - self.oy) / self.res)), int(math.floor((x - self.ox) / self.res))

    def xy(self, r: int, c: int) -> tuple[float, float]:
        return self.ox + (c + 0.5) * self.res, self.oy + (r + 0.5) * self.res


@dataclass
class LoopCandidate:
    id: str
    clearance_m: float
    points: list[tuple[float, float]]          # 逆時針（ccw）一圈，不含 overlap；第一個點離車子最近
    area_m2: float
    enclosed: bool                              # False：範圍碰到 max_radius_m 邊界（門開著、通到走廊）
    notes: list[str] = field(default_factory=list)
    center: tuple[float, float] | None = None

    def route(self, direction: str = "ccw", overlap: int = 1) -> list[tuple[float, float, float]]:
        """要依序送出的 (x, y, yaw 度)：繞一圈回到第一個點，再多走 overlap 個點。yaw 朝向下一個點。"""
        pts = list(self.points)
        if direction == "cw":
            pts = [pts[0]] + pts[1:][::-1]
        seq = pts + pts[: 1 + max(0, overlap)]
        out = []
        for i, (x, y) in enumerate(seq):
            nx, ny = seq[i + 1] if i + 1 < len(seq) else (2 * x - seq[i - 1][0], 2 * y - seq[i - 1][1])
            out.append((round(x, 2), round(y, 2), round(math.degrees(math.atan2(ny - y, nx - x)), 1)))
        return out

    def length_m(self, direction: str = "ccw", overlap: int = 1, start: tuple[float, float] | None = None) -> float:
        r = self.route(direction, overlap)
        d = sum(math.dist(a[:2], b[:2]) for a, b in zip(r, r[1:]))
        return d + (math.dist(start, r[0][:2]) if start else 0.0)

    def summary(self, cfg: dict, start: tuple[float, float] | None = None) -> dict:
        ov = cfg.get("overlap_waypoints", 1)
        n = len(self.route("ccw", ov))
        length = self.length_m("ccw", ov, start)
        est_s = length / cfg.get("assumed_speed_mps", 0.25) + n * cfg.get("per_waypoint_s", 4.0)
        return {"id": self.id, "clearance_m": self.clearance_m, "waypoints": n, "length_m": round(length, 1),
                "est_minutes": round(est_s / 60, 1), "area_m2": round(self.area_m2, 1),
                "enclosed": self.enclosed, "notes": self.notes}


def _shift_or(m: np.ndarray, diag: bool) -> np.ndarray:
    p = m.copy()
    p[1:, :] |= m[:-1, :]
    p[:-1, :] |= m[1:, :]
    p[:, 1:] |= m[:, :-1]
    p[:, :-1] |= m[:, 1:]
    if diag:
        p[1:, 1:] |= m[:-1, :-1]
        p[1:, :-1] |= m[:-1, 1:]
        p[:-1, 1:] |= m[1:, :-1]
        p[:-1, :-1] |= m[1:, 1:]
    return p


def dilate(m: np.ndarray, n: int) -> np.ndarray:
    """往外長 n 格；4 鄰和 8 鄰交替，形狀接近八角形（比方形更接近真正的距離）。"""
    for i in range(n):
        m = _shift_or(m, diag=(i % 2 == 1))
    return m


def flood(allowed: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    reg = np.zeros_like(allowed)
    if not allowed[seed]:
        return reg
    reg[seed] = True
    while True:
        nxt = _shift_or(reg, diag=False) & allowed
        if (nxt == reg).all():
            return reg
        reg = nxt


def _nearest(mask: np.ndarray, rc: tuple[int, int], max_cells: int) -> tuple[int, int] | None:
    r0, c0 = rc
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    d = (rows - r0) ** 2 + (cols - c0) ** 2
    k = int(np.argmin(d))
    return (int(rows[k]), int(cols[k])) if d[k] <= max_cells ** 2 else None


def _turn_deg(a, b, c) -> float:
    h1 = math.atan2(b[1] - a[1], b[0] - a[0])
    h2 = math.atan2(c[1] - b[1], c[0] - b[0])
    return abs(math.degrees(math.atan2(math.sin(h2 - h1), math.cos(h2 - h1))))


def _simplify(pts: list, min_sp: float, max_sp: float, keep_deg: float) -> list:
    if len(pts) < 3:
        return pts
    kept = [pts[0]]
    for p in pts[1:]:
        if math.dist(p, kept[-1]) >= min_sp:
            kept.append(p)
    if len(kept) > 2 and math.dist(kept[-1], kept[0]) < min_sp:
        kept.pop()
    changed = True
    while changed and len(kept) > 3:
        changed = False
        for i in range(1, len(kept)):
            a, b, c = kept[i - 1], kept[i], kept[(i + 1) % len(kept)]
            if _turn_deg(a, b, c) < keep_deg and math.dist(a, c) <= max_sp:
                del kept[i]
                changed = True
                break
    return kept


def plan_loops(costmap: dict, pose: dict, cfg: dict) -> tuple[list[LoopCandidate], dict]:
    """pose: {"x", "y", "yaw"}（map frame，度）。回傳 (候選路線, 給人和模型看的資訊)。"""
    g = Grid.from_msg(costmap)
    R = float(cfg.get("max_radius_m", 8.0))
    lethal = int(cfg.get("lethal_cost", 99))
    info: dict = {"resolution": g.res}

    # 只處理車子周圍的視窗（快很多）
    pad = int(math.ceil((R + 1.0) / g.res))
    r0, c0 = g.cell(pose["x"], pose["y"])
    h, w = g.data.shape
    rlo, rhi, clo, chi = max(0, r0 - pad), min(h, r0 + pad + 1), max(0, c0 - pad), min(w, c0 + pad + 1)
    if rlo >= rhi or clo >= chi:
        info["reason"] = "robot is outside the costmap"
        return [], info
    sub = g.data[rlo:rhi, clo:chi]
    win = Grid(sub, g.res, g.ox + clo * g.res, g.oy + rlo * g.res)
    info["window"] = (win.ox, win.oy, sub.shape[1], sub.shape[0])
    free = (sub >= 0) & (sub < lethal)
    rr, cc = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
    rc = (r0 - rlo, c0 - clo)
    disk = (rr - rc[0]) ** 2 + (cc - rc[1]) ** 2 <= (R / g.res) ** 2
    seed = rc if 0 <= rc[0] < sub.shape[0] and 0 <= rc[1] < sub.shape[1] and free[rc] else \
        _nearest(free & disk, rc, int(0.6 / g.res))
    if seed is None:
        info["reason"] = "no free costmap cell within 0.6 m of the robot"
        return [], info
    reach = flood(free & disk, seed)
    area = float(reach.sum()) * g.res ** 2
    info["reach_area_m2"] = round(area, 1)
    # 搜尋圓的最外圈（視窗比圓大 1 m，roll 不會繞到圓上）
    edge = disk & ~(np.roll(disk, 1, 0) & np.roll(disk, -1, 0) & np.roll(disk, 1, 1) & np.roll(disk, -1, 1))
    enclosed = not bool((reach & edge).any())
    info["enclosed"] = enclosed
    info["reach"] = reach
    info["win"] = win
    if area < cfg.get("min_area_m2", 3.0):
        info["reason"] = f"reachable free area is only {area:.1f} m2 (costmap may not show this room yet)"
        return [], info
    blocked = ~free
    cands: list[LoopCandidate] = []
    ids = iter("ABCDEFGH")
    for clr in cfg.get("clearances_m", [0.6, 0.35]):
        safe = reach & ~dilate(blocked, int(math.ceil(clr / g.res)))
        s_seed = _nearest(safe, seed, int((R + 1) / g.res))
        if s_seed is None:
            continue
        # 只在「離障礙夠遠」的範圍裡淹：比 2×clearance 窄的門口過不去，路線自然留在這個房間裡
        comp = flood(safe, s_seed)
        cy, cx = np.argwhere(comp).mean(axis=0)
        center = win.xy(int(round(cy)), int(round(cx)))
        comp_enclosed = not bool((comp & edge).any())
        pts = []
        n = int(cfg.get("rays", 36))
        step = g.res / 2
        for k in range(n):
            a = 2 * math.pi * k / n
            last = None
            t = 0.0
            while t <= R + 1.0:
                x, y = center[0] + t * math.cos(a), center[1] + t * math.sin(a)
                r, c = win.cell(x, y)
                if not (0 <= r < sub.shape[0] and 0 <= c < sub.shape[1]):
                    break
                if comp[r, c]:
                    last = win.xy(r, c)
                t += step
            if last is not None:
                pts.append(last)
        if len(pts) < cfg.get("min_ray_coverage", 0.6) * n:
            continue                           # 射線大多碰不到：只剩房間一角，繞不了一圈（clearance 太大）
        pts = _simplify(pts, cfg.get("min_spacing_m", 0.8), cfg.get("max_spacing_m", 2.5),
                        cfg.get("keep_turn_deg", 20.0))
        mx = int(cfg.get("max_waypoints", 16))
        sp = cfg.get("min_spacing_m", 0.8)
        while len(pts) > mx:
            sp *= 1.25
            pts = _simplify(pts, sp, cfg.get("max_spacing_m", 2.5) * 1.25, cfg.get("keep_turn_deg", 20.0))
        if len(pts) < 3:
            continue
        k0 = min(range(len(pts)), key=lambda i: math.dist(pts[i], (pose["x"], pose["y"])))
        pts = pts[k0:] + pts[:k0]
        notes = []
        if not comp_enclosed:
            notes.append("free space continues past the search radius (open door / corridor?)")
        cand = LoopCandidate(next(ids), float(clr), [(round(x, 2), round(y, 2)) for x, y in pts],
                             float(comp.sum()) * g.res ** 2, comp_enclosed, notes)
        cand.center = (round(center[0], 2), round(center[1], 2))
        # 跟前一個候選幾乎一樣就不要（窄房間時兩種 clearance 會算出同一條）
        if cands and len(cands[-1].points) == len(cand.points) and all(
                math.dist(p, q) < 0.15 for p, q in zip(cands[-1].points, cand.points)):
            continue
        cands.append(cand)
    if not cands:
        info["reason"] = "no loop with enough clearance from obstacles"
    return cands, info


# ── 給人和模型看的俯視圖 ─────────────────────────────────────────
COLORS = [(220, 40, 40), (30, 110, 230), (20, 160, 60), (200, 120, 0)]


def render(costmap: dict, pose: dict, cands: list[LoopCandidate], info: dict, path: str | Path,
           visited: list[tuple[float, float]] | None = None, px: int = 640) -> Path:
    """俯視圖：+x 向右、+y 向上。白 = 空地、黑 = 障礙/膨脹、灰 = 未知、淺藍 = 這個房間能走到的範圍、
    彩色線 = 候選路線（數字是順序，ccw）、綠色三角形 = 車子（尖端是車頭）。"""
    from PIL import Image as PImage, ImageDraw

    win: Grid | None = info.get("win")
    if win is None:
        g = Grid.from_msg(costmap)
        win = g
    d = win.data
    img = np.full(d.shape + (3,), 255, np.uint8)
    img[(d >= 1) & (d < 99)] = (215, 215, 215)
    img[d >= 99] = (25, 25, 25)
    img[d < 0] = (150, 150, 150)
    reach = info.get("reach")
    if reach is not None and reach.shape == d.shape:
        img[reach & (d < 1) & (d >= 0)] = (205, 228, 250)
    im = PImage.fromarray(img[::-1].copy())      # row 0 在下面
    s = px / max(d.shape)
    im = im.resize((max(1, int(d.shape[1] * s)), max(1, int(d.shape[0] * s))), PImage.NEAREST)
    dr = ImageDraw.Draw(im)
    H = im.size[1]

    def P(x, y):
        return ((x - win.ox) / win.res * s, H - (y - win.oy) / win.res * s)

    for k, c in enumerate(cands):
        col = COLORS[k % len(COLORS)]
        pts = [P(*p) for p in c.points] + [P(*c.points[0])]
        dr.line(pts, fill=col, width=3)
        for i, p in enumerate(c.points):
            q = P(*p)
            dr.ellipse([q[0] - 4, q[1] - 4, q[0] + 4, q[1] + 4], fill=col)
            if k == 0 or i == 0:
                dr.text((q[0] + 5, q[1] - 12), f"{c.id}{i}" if i == 0 else str(i), fill=col)
    if visited:
        dr.line([P(*p) for p in visited], fill=(255, 0, 255), width=2)
    x, y, yaw = pose["x"], pose["y"], math.radians(pose["yaw"])
    tip = P(x + 0.45 * math.cos(yaw), y + 0.45 * math.sin(yaw))
    l = P(x + 0.25 * math.cos(yaw + 2.5), y + 0.25 * math.sin(yaw + 2.5))
    r = P(x + 0.25 * math.cos(yaw - 2.5), y + 0.25 * math.sin(yaw - 2.5))
    dr.polygon([tip, l, r], fill=(0, 170, 0))
    y0 = 4
    for k, c in enumerate(cands):
        dr.text((6, y0), f"{c.id}: clearance {c.clearance_m:.2f} m, {len(c.points)} points"
                + ("" if c.enclosed else ", NOT enclosed"), fill=COLORS[k % len(COLORS)])
        y0 += 14
    dr.text((6, H - 16), f"1 grid px = {win.res:.2f} m, +x right, +y up; green = robot", fill=(90, 90, 90))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path

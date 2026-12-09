"""即時 nvblox 靜態佔據網格 vs 靜態參考地圖牆面貼合度檢查（純幾何、無副作用、不依賴 scipy）。

用途：
  1. 唯讀定位健檢（check_localization_alignment skill）：原地抓 1 幀 /nvblox_node/static_occupancy_grid
     與當下 TF，量化目前 map->base_link 貼不貼牆、估計局部偏移（公尺／度），並輸出紅綠對比疊圖 PNG。
  2. 未來可作為自動重定位（recovery_agent）的獨立幾何裁判與衝突仲裁來源。

設計重點：
  - 不依賴 scipy：利用歐氏距離平方的可分離性，在純 numpy 中以 O(R·H·W) 算出精確截斷距離場（< 15 ms）。
  - 所有操作都是唯讀：絕不發送 /initialpose、不觸發 cuVGL、不動車。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from PIL import Image, ImageDraw
from pydantic import BaseModel

from robot.paths import project_path


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def exact_truncated_edt(occ_mask: np.ndarray, resolution: float, max_dist_m: float = 1.0) -> np.ndarray:
    """純 numpy 精確 2D 歐氏距離變換（截斷在 max_dist_m）。

    occ_mask: bool 2D array，True 代表參考地圖的牆壁／障礙像素。
    回傳 float32 array，單位為公尺；超過 max_dist_m 的像素回傳 max_dist_m。
    """
    h, w = occ_mask.shape
    r = max(1, int(math.ceil(max_dist_m / resolution)))
    inf = float((r + 1) ** 2 + 1)

    # Pass 1：水平方向精確最小距離平方
    dx2 = np.where(occ_mask, 0.0, inf).astype(np.float32)
    for k in range(1, r + 1):
        k2 = float(k * k)
        # 左邊 k 格有牆 → 填 k^2
        np.minimum(dx2[:, k:], np.where(occ_mask[:, :-k], k2, inf), out=dx2[:, k:])
        # 右邊 k 格有牆 → 填 k^2
        np.minimum(dx2[:, :-k], np.where(occ_mask[:, k:], k2, inf), out=dx2[:, :-k])

    # Pass 2：垂直方向精確最小距離平方（利用 (x-u)^2 + (y-v)^2 可分離性）
    d2 = dx2.copy()
    for k in range(1, r + 1):
        k2 = float(k * k)
        np.minimum(d2[k:, :], dx2[:-k, :] + k2, out=d2[k:, :])
        np.minimum(d2[:-k, :], dx2[k:, :] + k2, out=d2[:-k, :])

    dist_m = np.sqrt(np.minimum(d2, float(r * r))) * float(resolution)
    return np.minimum(dist_m, float(max_dist_m)).astype(np.float32)


def extract_local_points(
    grid_msg: dict,
    odom_to_base: tuple[float, float, float],
    *,
    occ_threshold: int = 50,
    min_range_m: float = 0.4,
    max_range_m: float = 7.0,
    max_points: int = 8000,
) -> np.ndarray:
    """從 OccupancyGrid（odom frame）擷取佔據格子並轉到車體座標系 base_link（Nx2 float64）。"""
    info = grid_msg["info"]
    w, h = int(info["width"]), int(info["height"])
    res = float(info["resolution"])
    ox = float(info["origin"]["position"]["x"])
    oy = float(info["origin"]["position"]["y"])
    data = np.asarray(grid_msg["data"], dtype=np.int16)
    if data.size != w * h:
        raise ValueError(f"OccupancyGrid data length {data.size} != {w}*{h}")

    idx = np.flatnonzero(data >= occ_threshold)
    if idx.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    iy, ix = np.divmod(idx, w)
    gx = ox + (ix.astype(np.float64) + 0.5) * res
    gy = oy + (iy.astype(np.float64) + 0.5) * res

    ob_x, ob_y, ob_yaw = odom_to_base
    c, s = math.cos(-ob_yaw), math.sin(-ob_yaw)
    dx = gx - ob_x
    dy = gy - ob_y
    bx = c * dx - s * dy
    by = s * dx + c * dy

    r2 = bx * bx + by * by
    keep = (r2 >= min_range_m * min_range_m) & (r2 <= max_range_m * max_range_m)
    pts = np.column_stack((bx[keep], by[keep]))
    if pts.shape[0] > max_points:
        step = max(1, pts.shape[0] // max_points)
        pts = pts[::step]
    return pts


class WallScore(BaseModel):
    x: float
    y: float
    yaw_deg: float
    n_pts: int
    in_bounds_pts: int
    hit_20cm: float
    hit_35cm: float
    mean_dist_m: float
    distinctive: bool = False
    distinct_margin_m: float = 0.0


class AlignmentCheck(BaseModel):
    reported: WallScore
    best_local: WallScore
    drift_m: float
    drift_deg: float
    verdict: Literal["aligned", "mild_drift", "misaligned", "inconclusive"]
    summary: str
    overlay_path: str | None = None


class WallMatcher:
    """載入一張靜態參考地圖並計算即時 nvblox 局部點雲的牆面貼合度。"""

    def __init__(self, map_yaml: str | Path, *, occ_pixel_max: int = 100, trunc_dist_m: float = 0.60):
        yaml_path = Path(map_yaml)
        if not yaml_path.is_absolute():
            yaml_path = project_path(yaml_path)
        meta = yaml.safe_load(yaml_path.read_text())
        img_path = (yaml_path.parent / meta["image"]).resolve()
        self.map_yaml = yaml_path
        self.img = np.array(Image.open(img_path).convert("L"))
        self.h, self.w = self.img.shape
        self.res = float(meta["resolution"])
        self.ox = float(meta["origin"][0])
        self.oy = float(meta["origin"][1])
        self.trunc_dist_m = float(trunc_dist_m)
        occ_mask = self.img < occ_pixel_max
        self.dist_m = exact_truncated_edt(occ_mask, self.res, max_dist_m=max(1.0, self.trunc_dist_m))

    def _raw_eval(self, x: float, y: float, yaw_rad: float, pts_base: np.ndarray) -> tuple[float, float, float, int]:
        if pts_base.shape[0] == 0:
            return self.trunc_dist_m, 0.0, 0.0, 0
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        mx = x + c * pts_base[:, 0] - s * pts_base[:, 1]
        my = y + s * pts_base[:, 0] + c * pts_base[:, 1]
        ix = np.floor((mx - self.ox) / self.res).astype(np.int32)
        iy = (self.h - 1) - np.floor((my - self.oy) / self.res).astype(np.int32)
        valid = (ix >= 0) & (ix < self.w) & (iy >= 0) & (iy < self.h)
        n_valid = int(valid.sum())
        if n_valid < 20:
            return self.trunc_dist_m, 0.0, 0.0, n_valid
        d = self.dist_m[iy[valid], ix[valid]]
        # 界外點當作最大懲罰距離，避免把點雲推到地圖外騙取低分
        n_tot = pts_base.shape[0]
        sum_d = float(np.minimum(d, self.trunc_dist_m).sum()) + (n_tot - n_valid) * self.trunc_dist_m
        mean_d = sum_d / n_tot
        hit20 = float((d <= 0.20).sum()) / n_tot
        hit35 = float((d <= 0.35).sum()) / n_tot
        return mean_d, hit20, hit35, n_valid

    def score(
        self,
        x: float,
        y: float,
        yaw_deg: float,
        pts_base: np.ndarray,
        *,
        check_distinct: bool = True,
        perturb_xy_m: float = 0.8,
        perturb_yaw_deg: float = 15.0,
        distinct_min_delta_m: float = 0.035,
    ) -> WallScore:
        yaw_rad = math.radians(yaw_deg)
        mean_d, hit20, hit35, n_valid = self._raw_eval(x, y, yaw_rad, pts_base)
        margin = 0.0
        distinctive = False
        if check_distinct and pts_base.shape[0] >= 50:
            sub = pts_base[::2] if pts_base.shape[0] > 800 else pts_base
            deltas = []
            for dx, dy, da in (
                (perturb_xy_m, 0.0, 0.0),
                (-perturb_xy_m, 0.0, 0.0),
                (0.0, perturb_xy_m, 0.0),
                (0.0, -perturb_xy_m, 0.0),
                (0.0, 0.0, perturb_yaw_deg),
                (0.0, 0.0, -perturb_yaw_deg),
            ):
                pd, _, _, _ = self._raw_eval(x + dx, y + dy, math.radians(yaw_deg + da), sub)
                deltas.append(pd - mean_d)
            margin = float(min(deltas)) if deltas else 0.0
            distinctive = margin >= distinct_min_delta_m
        return WallScore(
            x=round(x, 3),
            y=round(y, 3),
            yaw_deg=round(_wrap_deg(yaw_deg), 1),
            n_pts=int(pts_base.shape[0]),
            in_bounds_pts=n_valid,
            hit_20cm=round(hit20, 4),
            hit_35cm=round(hit35, 4),
            mean_dist_m=round(mean_d, 4),
            distinctive=distinctive,
            distinct_margin_m=round(margin, 4),
        )

    def local_search(
        self,
        x0: float,
        y0: float,
        yaw0_deg: float,
        pts_base: np.ndarray,
        *,
        search_xy_m: float = 2.5,
        search_yaw_deg: float = 30.0,
    ) -> WallScore:
        """在 (x0, y0, yaw0_deg) 附近做粗到細向量化搜尋，找最貼合參考牆面的位姿。"""
        if pts_base.shape[0] < 20:
            return self.score(x0, y0, yaw0_deg, pts_base, check_distinct=False)

        # 粗搜：每 0.25 m / 5°，用最多 ~500 個均勻抽樣點
        step_sub = max(1, pts_base.shape[0] // 500)
        sub = pts_base[::step_sub]
        dxs = np.arange(-search_xy_m, search_xy_m + 1e-6, 0.25)
        dys = np.arange(-search_xy_m, search_xy_m + 1e-6, 0.25)
        gy, gx = np.meshgrid(dys, dxs, indexing="ij")
        tx = (x0 + gx.ravel())[:, None]  # (G, 1)
        ty = (y0 + gy.ravel())[:, None]  # (G, 1)
        n_sub = sub.shape[0]

        best_cost = float("inf")
        best_pose = (x0, y0, yaw0_deg)
        for da in np.arange(-search_yaw_deg, search_yaw_deg + 1e-6, 5.0):
            yaw_deg = _wrap_deg(yaw0_deg + float(da))
            yaw_rad = math.radians(yaw_deg)
            c, s = math.cos(yaw_rad), math.sin(yaw_rad)
            rx = (c * sub[:, 0] - s * sub[:, 1])[None, :]  # (1, P)
            ry = (s * sub[:, 0] + c * sub[:, 1])[None, :]  # (1, P)
            ix = np.floor((tx + rx - self.ox) / self.res).astype(np.int32)
            iy = (self.h - 1) - np.floor((ty + ry - self.oy) / self.res).astype(np.int32)
            valid = (ix >= 0) & (ix < self.w) & (iy >= 0) & (iy < self.h)
            ix_c = np.clip(ix, 0, self.w - 1)
            iy_c = np.clip(iy, 0, self.h - 1)
            d = np.where(valid, np.minimum(self.dist_m[iy_c, ix_c], self.trunc_dist_m), self.trunc_dist_m)
            costs = d.mean(axis=1)
            j = int(np.argmin(costs))
            if float(costs[j]) < best_cost:
                best_cost = float(costs[j])
                best_pose = (float(tx[j, 0]), float(ty[j, 0]), yaw_deg)

        # 細搜：±0.25 m（0.05 m 步進）/ ±5°（1° 步進），用最多 ~1500 個點
        bx, by, byaw = best_pose
        step_fine = max(1, pts_base.shape[0] // 1500)
        sub_f = pts_base[::step_fine]
        fdxs = np.arange(-0.25, 0.251, 0.05)
        fdys = np.arange(-0.25, 0.251, 0.05)
        fgy, fgx = np.meshgrid(fdys, fdxs, indexing="ij")
        ftx = (bx + fgx.ravel())[:, None]
        fty = (by + fgy.ravel())[:, None]

        best_cost = float("inf")
        for da in np.arange(-5.0, 5.1, 1.0):
            yaw_deg = _wrap_deg(byaw + float(da))
            yaw_rad = math.radians(yaw_deg)
            c, s = math.cos(yaw_rad), math.sin(yaw_rad)
            rx = (c * sub_f[:, 0] - s * sub_f[:, 1])[None, :]
            ry = (s * sub_f[:, 0] + c * sub_f[:, 1])[None, :]
            ix = np.floor((ftx + rx - self.ox) / self.res).astype(np.int32)
            iy = (self.h - 1) - np.floor((fty + ry - self.oy) / self.res).astype(np.int32)
            valid = (ix >= 0) & (ix < self.w) & (iy >= 0) & (iy < self.h)
            ix_c = np.clip(ix, 0, self.w - 1)
            iy_c = np.clip(iy, 0, self.h - 1)
            d = np.where(valid, np.minimum(self.dist_m[iy_c, ix_c], self.trunc_dist_m), self.trunc_dist_m)
            costs = d.mean(axis=1)
            j = int(np.argmin(costs))
            if float(costs[j]) < best_cost:
                best_cost = float(costs[j])
                best_pose = (float(ftx[j, 0]), float(fty[j, 0]), yaw_deg)

        return self.score(best_pose[0], best_pose[1], best_pose[2], pts_base, check_distinct=True)

    def check_alignment(
        self,
        x: float,
        y: float,
        yaw_deg: float,
        pts_base: np.ndarray,
        cfg: dict | None = None,
        overlay_path: Path | None = None,
    ) -> AlignmentCheck:
        c = cfg or {}
        min_pts = int(c.get("min_points", 150))
        rep = self.score(x, y, yaw_deg, pts_base, check_distinct=True)
        if rep.n_pts < min_pts:
            best = rep
            drift_m, drift_deg = 0.0, 0.0
            verdict: Literal["aligned", "mild_drift", "misaligned", "inconclusive"] = "inconclusive"
            summary = f"inconclusive: only {rep.n_pts} local nvblox points (< {min_pts})"
        else:
            best = self.local_search(
                x, y, yaw_deg, pts_base,
                search_xy_m=float(c.get("search_xy_m", 2.5)),
                search_yaw_deg=float(c.get("search_yaw_deg", 30.0)),
            )
            drift_m = round(math.hypot(best.x - rep.x, best.y - rep.y), 2)
            drift_deg = round(abs(_wrap_deg(best.yaw_deg - rep.yaw_deg)), 1)
            hit20_gain = best.hit_20cm - rep.hit_20cm

            strong_hit20 = float(c.get("strong_hit20", 0.65))
            strong_mean_dist = float(c.get("strong_mean_dist_m", 0.15))
            ok_hit20 = float(c.get("ok_hit20", 0.55))
            ok_mean_dist = float(c.get("ok_mean_dist_m", 0.22))
            ok_drift_m = float(c.get("ok_drift_m", 0.40))
            ok_drift_deg = float(c.get("ok_drift_deg", 8.0))
            movable_min_hit20 = float(c.get("movable_min_hit20", 0.30))
            movable_max_mean_dist = float(c.get("movable_max_mean_dist_m", 0.38))
            movable_max_gain = float(c.get("movable_max_gain", 0.10))
            min_misaligned_gain = float(c.get("min_misaligned_gain", 0.15))

            if rep.hit_20cm >= strong_hit20 and rep.mean_dist_m <= strong_mean_dist:
                # 已貼牆保底：當下回報位姿本身高度貼合牆面時，不被平行牆面的局部高分誤拉成 misaligned
                verdict = "aligned"
            elif (
                rep.hit_20cm >= ok_hit20
                and rep.mean_dist_m <= ok_mean_dist
                and drift_m <= ok_drift_m
                and drift_deg <= ok_drift_deg
            ):
                verdict = "aligned"
            elif (
                rep.hit_20cm >= movable_min_hit20
                and rep.mean_dist_m <= movable_max_mean_dist
                and drift_m <= ok_drift_m
                and drift_deg <= ok_drift_deg
                and hit20_gain < movable_max_gain
            ):
                # 可移動桌椅區：絕對 hit20 受椅位變動拉低，但偏移極小且局部搜尋無顯著提升
                verdict = "aligned"
            elif (
                rep.hit_20cm >= float(c.get("warn_hit20", 0.42))
                and drift_m <= float(c.get("warn_drift_m", 0.80))
                and drift_deg <= float(c.get("warn_drift_deg", 15.0))
            ) or (
                rep.hit_20cm >= movable_min_hit20
                and rep.mean_dist_m <= movable_max_mean_dist
                and hit20_gain < min_misaligned_gain
            ):
                verdict = "mild_drift"
            else:
                verdict = "misaligned"
            summary = (
                f"{verdict}: reported ({rep.x:.2f}, {rep.y:.2f}, {rep.yaw_deg:.1f}°) "
                f"hit<=20cm={rep.hit_20cm*100:.1f}%, hit<=35cm={rep.hit_35cm*100:.1f}%, "
                f"mean_dist={rep.mean_dist_m:.2f}m ({rep.n_pts} pts); "
                f"best local match ({best.x:.2f}, {best.y:.2f}, {best.yaw_deg:.1f}°) "
                f"hit<=20cm={best.hit_20cm*100:.1f}% (gain {hit20_gain*100:+.1f}%, est drift {drift_m:.2f}m / {drift_deg:.1f}°)"
            )

        saved = None
        if overlay_path is not None and pts_base.shape[0] > 0:
            self.render_overlay(rep, best, pts_base, overlay_path, drift_m=drift_m, drift_deg=drift_deg)
            saved = str(overlay_path)

        return AlignmentCheck(
            reported=rep,
            best_local=best,
            drift_m=drift_m,
            drift_deg=drift_deg,
            verdict=verdict,
            summary=summary,
            overlay_path=saved,
        )

    def compare_poses(
        self,
        cur: tuple[float, float, float],
        cand: tuple[float, float, float],
        pts_base: np.ndarray,
        *,
        overlay_path: Path | None = None,
        cur_label: str = "Current",
        cand_label: str = "cuVGL",
    ) -> tuple[WallScore, WallScore, str | None]:
        """用同一幀局部 nvblox 點雲直接對兩個明確候選位姿評分（不做無約束搜尋），並可輸出並排對照疊圖。"""
        cur_score = self.score(cur[0], cur[1], cur[2], pts_base, check_distinct=False)
        cand_score = self.score(cand[0], cand[1], cand[2], pts_base, check_distinct=False)
        saved = None
        if overlay_path is not None and pts_base.shape[0] > 0:
            dist_m = round(math.hypot(cand_score.x - cur_score.x, cand_score.y - cur_score.y), 2)
            dyaw = round(abs(_wrap_deg(cand_score.yaw_deg - cur_score.yaw_deg)), 1)
            self.render_overlay(
                cur_score, cand_score, pts_base, overlay_path,
                drift_m=dist_m, drift_deg=dyaw,
                left_label=cur_label, right_label=cand_label,
            )
            saved = str(overlay_path)
        return cur_score, cand_score, saved

    def render_overlay(
        self,
        reported: WallScore,
        best: WallScore,
        pts_base: np.ndarray,
        out_path: Path,
        *,
        drift_m: float = 0.0,
        drift_deg: float = 0.0,
        half_m: float = 7.5,
        left_label: str = "Reported",
        right_label: str = "Best local",
    ) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cx = (reported.x + best.x) * 0.5
        cy = (reported.y + best.y) * 0.5

        def panel(s: WallScore, color: tuple[int, int, int], title: str) -> Image.Image:
            rgb = Image.fromarray(self.img).convert("RGB")
            draw = ImageDraw.Draw(rgb)
            yr = math.radians(s.yaw_deg)
            c, sn = math.cos(yr), math.sin(yr)
            mx = s.x + c * pts_base[:, 0] - sn * pts_base[:, 1]
            my = s.y + sn * pts_base[:, 0] + c * pts_base[:, 1]
            ix = np.floor((mx - self.ox) / self.res).astype(np.int32)
            iy = (self.h - 1) - np.floor((my - self.oy) / self.res).astype(np.int32)
            valid = (ix >= 0) & (ix < self.w) & (iy >= 0) & (iy < self.h)
            arr = np.array(rgb)
            arr[iy[valid], ix[valid]] = color
            rgb = Image.fromarray(arr)
            draw = ImageDraw.Draw(rgb)
            rx = int((s.x - self.ox) / self.res)
            ry = self.h - 1 - int((s.y - self.oy) / self.res)
            ax = int((s.x + 0.8 * c - self.ox) / self.res)
            ay = self.h - 1 - int((s.y + 0.8 * sn - self.oy) / self.res)
            draw.ellipse((rx - 4, ry - 4, rx + 4, ry + 4), fill=(0, 120, 255), outline=(255, 255, 255))
            draw.line((rx, ry, ax, ay), fill=(0, 255, 255), width=2)
            x0 = max(0, int((cx - half_m - self.ox) / self.res))
            x1 = min(self.w, int((cx + half_m - self.ox) / self.res))
            y0 = max(0, self.h - 1 - int((cy + half_m - self.oy) / self.res))
            y1 = min(self.h, self.h - 1 - int((cy - half_m - self.oy) / self.res))
            crop = rgb.crop((x0, y0, max(x0 + 10, x1), max(y0 + 10, y1))).resize((520, 520), Image.NEAREST)
            d2 = ImageDraw.Draw(crop)
            d2.rectangle((0, 0, 520, 24), fill=(20, 20, 20))
            d2.text((8, 6), title, fill=(255, 255, 255))
            return crop

        left = panel(
            reported, (230, 50, 50),
            f"{left_label} ({reported.x:.2f},{reported.y:.2f},{reported.yaw_deg:.1f}d) hit20={reported.hit_20cm*100:.0f}%",
        )
        right = panel(
            best, (0, 200, 80),
            f"{right_label} ({best.x:.2f},{best.y:.2f},{best.yaw_deg:.1f}d) hit20={best.hit_20cm*100:.0f}% (diff {drift_m:.2f}m/{drift_deg:.1f}d)",
        )
        canvas = Image.new("RGB", (1050, 520), (40, 40, 40))
        canvas.paste(left, (0, 0))
        canvas.paste(right, (530, 0))
        canvas.save(out_path)
        return out_path


def append_check_log(log_dir: Path, check: AlignmentCheck, *, place: str | None = None, guard: str | None = None) -> None:
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        rec = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "place": place,
            "guard": guard,
            **check.model_dump(),
        }
        with open(log_dir / f"{time.strftime('%Y%m%d')}.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass

"""把舊地圖的 map 座標換算到新地圖：用兩張 occupancy map 的牆（值 0）求剛體轉換（旋轉＋平移）。

uv run python maps/align_maps.py maps/5F maps/ZED_02b [x,y,yaw ...]

做法：
  1. 每 0.5° 轉一次舊地圖的牆點，用 FFT 互相關找最佳平移（粗略，格子 0.05 m）。
  2. 取最好的幾個角度，再用截斷距離（robust chamfer）做 Nelder-Mead 微調。
  3. 報告：牆點落在新地圖牆附近的比例、舊地圖空地被轉到新地圖牆上的比例（越低越好）。
輸出 new = R(theta) * old + t；yaw_new = yaw_old + theta。
"""
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage, optimize, signal


def load(folder):
    folder = Path(folder)
    meta = yaml.safe_load((folder / "occupancy_map.yaml").read_text())
    a = np.array(Image.open(folder / meta["image"]).convert("L"))
    return a, meta["resolution"], meta["origin"][:2]


def world_pts(a, res, origin, value):
    H = a.shape[0]
    r, c = np.nonzero(a == value)
    return np.column_stack([origin[0] + (c + 0.5) * res, origin[1] + (H - 1 - r + 0.5) * res])


def rot(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


def main():
    old_a, res, old_o = load(sys.argv[1])
    new_a, res2, new_o = load(sys.argv[2])
    assert abs(res - res2) < 1e-9
    old_occ = world_pts(old_a, res, old_o, 0)
    old_free = world_pts(old_a, res, old_o, 254)
    H, W = new_a.shape
    new_occ_mask = new_a == 0
    # 新地圖到最近牆的距離（公尺）
    dist = ndimage.distance_transform_edt(~new_occ_mask) * res
    target = ndimage.gaussian_filter(new_occ_mask.astype(float), 1.5)

    def to_cell(p):
        c = (p[:, 0] - new_o[0]) / res - 0.5
        r = H - 1 - ((p[:, 1] - new_o[1]) / res - 0.5)
        return r, c

    def cost(params, trunc=0.3):
        th, tx, ty = params
        p = old_occ @ rot(th).T + [tx, ty]
        r, c = to_cell(p)
        inside = (r >= 0) & (r < H - 1) & (c >= 0) & (c < W - 1)
        if inside.sum() < 0.2 * len(p):
            return 10.0
        d = ndimage.map_coordinates(dist, [r[inside], c[inside]], order=1)
        return float(np.minimum(d, trunc).mean())

    # 1) 粗搜：每個角度用 FFT 找平移
    pad = 200
    coarse = []
    for deg in np.arange(0, 360, 0.5):
        th = math.radians(deg)
        p = old_occ @ rot(th).T
        cmin = p.min(0)
        src_c = ((p - cmin) / res).astype(int)
        h, w = src_c[:, 1].max() + 1, src_c[:, 0].max() + 1
        src = np.zeros((h, w))
        src[h - 1 - src_c[:, 1], src_c[:, 0]] = 1
        big = np.pad(target, pad)
        corr = signal.fftconvolve(big, src[::-1, ::-1], mode="valid")
        i, j = np.unravel_index(np.argmax(corr), corr.shape)
        # src 左上角放在 big 的 (i, j) → 世界座標平移
        top_world_y = new_o[1] + (H - 1 - (i - pad)) * res + 0.5 * res
        left_world_x = new_o[0] + (j - pad) * res + 0.5 * res
        tx = left_world_x - cmin[0]
        ty = top_world_y - (cmin[1] + (h - 1) * res)
        coarse.append((corr[i, j], deg, tx, ty))
    coarse.sort(reverse=True)

    # 2) 微調前幾名
    best = None
    for score, deg, tx, ty in coarse[:6]:
        r = optimize.minimize(cost, [math.radians(deg), tx, ty], method="Nelder-Mead",
                              options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 2000,
                                       "initial_simplex": [[math.radians(deg), tx, ty],
                                                           [math.radians(deg + 1), tx, ty],
                                                           [math.radians(deg), tx + 0.2, ty],
                                                           [math.radians(deg), tx, ty + 0.2]]})
        print(f"  coarse {deg:6.1f}° corr={score:7.1f} → refined θ={math.degrees(r.x[0]) % 360:7.2f}° "
              f"t=({r.x[1]:.3f},{r.x[2]:.3f}) cost={r.fun:.4f}")
        if best is None or r.fun < best.fun:
            best = r
    th, tx, ty = best.x

    # 3) 品質
    p = old_occ @ rot(th).T + [tx, ty]
    r, c = to_cell(p)
    inside = (r >= 0) & (r < H - 1) & (c >= 0) & (c < W - 1)
    d = ndimage.map_coordinates(dist, [r[inside], c[inside]], order=1)
    q = old_free @ rot(th).T + [tx, ty]
    rq, cq = to_cell(q)
    iq = (rq >= 0) & (rq < H) & (cq >= 0) & (cq < W)
    vals = new_a[rq[iq].round().astype(int).clip(0, H - 1), cq[iq].round().astype(int).clip(0, W - 1)]
    print(f"\nθ = {math.degrees(th):.3f}°   t = ({tx:.3f}, {ty:.3f}) m")
    print(f"舊牆點在新地圖範圍內：{inside.mean():.0%}；其中離新牆 ≤0.10 m：{(d <= 0.10).mean():.0%}、"
          f"≤0.20 m：{(d <= 0.20).mean():.0%}、中位數 {np.median(d):.3f} m")
    print(f"舊空地落在新地圖：空地 {np.mean(vals == 254):.0%}、牆 {np.mean(vals == 0):.1%}、未探索 {np.mean(vals == 205):.0%}")
    np.save(Path(sys.argv[2]) / "_align_from_old.npy", np.array([th, tx, ty]))

    for arg in sys.argv[3:]:
        name, xyz = arg.split(":") if ":" in arg else ("", arg)
        x, y, yaw = map(float, xyz.split(","))
        nx, ny = rot(th) @ [x, y] + [tx, ty]
        nyaw = (yaw + math.degrees(th) + 180) % 360 - 180
        print(f"{name:12s} old ({x:7.2f}, {y:7.2f}, {yaw:6.0f}°) → new ({nx:7.2f}, {ny:7.2f}, {nyaw:6.0f}°)")


if __name__ == "__main__":
    main()

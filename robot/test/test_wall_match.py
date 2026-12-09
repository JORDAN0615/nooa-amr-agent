"""牆面幾何貼合度檢查（robot/wall_match.py）與唯讀 skill（check_localization_alignment）測試。

執行：uv run python -m robot.test.test_wall_match
"""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from robot.fake_rosbridge import serve
from robot.ros2_backend import Ros2Backend
from robot.skills import RobotSkills
from robot.wall_match import WallMatcher, exact_truncated_edt, extract_local_points

PORT = 9252
URL = f"ws://127.0.0.1:{PORT}"
MAP_YAML = Path("maps/2F_cafe/occupancy_map.yaml")
OUT_DIR = Path("runs/test_wall_match")


def _sample_map_walls_in_base(matcher: WallMatcher, x: float, y: float, yaw_deg: float,
                              r_min: float = 0.5, r_max: float = 6.5) -> np.ndarray:
    """從靜態參考地圖取出 (x, y, yaw_deg) 周圍的真實牆壁點並轉到車體座標系，用來做離線幾何驗證。"""
    occ_y, occ_x = np.nonzero(matcher.img < 100)
    wx = matcher.ox + (occ_x.astype(np.float64) + 0.5) * matcher.res
    wy = matcher.oy + ((matcher.h - 1 - occ_y).astype(np.float64) + 0.5) * matcher.res
    dx = wx - x
    dy = wy - y
    yr = math.radians(-yaw_deg)
    c, s = math.cos(yr), math.sin(yr)
    bx = c * dx - s * dy
    by = s * dx + c * dy
    r = np.hypot(bx, by)
    keep = (r >= r_min) & (r <= r_max)
    return np.column_stack((bx[keep], by[keep]))


def _make_grid_from_base_pts(pts_base: np.ndarray, ob_x: float, ob_y: float, ob_yaw: float,
                             res: float = 0.05) -> dict:
    """把車體局部點轉回 odom frame 並包成 nav_msgs/OccupancyGrid dict（模擬 nvblox 輸出）。"""
    c, s = math.cos(ob_yaw), math.sin(ob_yaw)
    ox_pts = ob_x + c * pts_base[:, 0] - s * pts_base[:, 1]
    oy_pts = ob_y + s * pts_base[:, 0] + c * pts_base[:, 1]
    x_min = float(ox_pts.min()) - 1.0
    y_min = float(oy_pts.min()) - 1.0
    w = int(math.ceil((float(ox_pts.max()) + 1.0 - x_min) / res))
    h = int(math.ceil((float(oy_pts.max()) + 1.0 - y_min) / res))
    grid = np.zeros((h, w), dtype=np.int16)
    ix = np.floor((ox_pts - x_min) / res).astype(int)
    iy = np.floor((oy_pts - y_min) / res).astype(int)
    valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    grid[iy[valid], ix[valid]] = 100
    return {
        "header": {"frame_id": "odom", "stamp": {"sec": 1000, "nanosec": 0}},
        "info": {
            "resolution": res,
            "width": w,
            "height": h,
            "origin": {"position": {"x": x_min, "y": y_min, "z": 0.0},
                       "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}},
        },
        "data": grid.ravel().tolist(),
    }


def test_exact_edt() -> None:
    rng = np.random.default_rng(42)
    occ = rng.random((40, 50)) < 0.05
    occ[10, 15] = True
    res, max_d = 0.05, 0.50
    got = exact_truncated_edt(occ, res, max_dist_m=max_d)
    oy, ox = np.nonzero(occ)
    yy, xx = np.mgrid[0:40, 0:50]
    brute = np.full((40, 50), max_d, dtype=np.float32)
    for py, px in zip(oy, ox):
        d = np.hypot(yy - py, xx - px) * res
        brute = np.minimum(brute, d)
    err = float(np.max(np.abs(got - brute)))
    assert err < 1e-5, f"EDT max error {err}"
    print(f"  ✅ 純 numpy 精確距離變換（exact_truncated_edt）與暴力法最大誤差 = {err:.2e} m")


def test_cafe_geometry() -> None:
    matcher = WallMatcher(MAP_YAML)
    true_x, true_y, true_yaw = 0.05, -0.05, 2.0  # room_202 附近
    pts = _sample_map_walls_in_base(matcher, true_x, true_y, true_yaw)
    assert pts.shape[0] >= 500, pts.shape

    # 1. 對齊狀態 → aligned
    chk_ok = matcher.check_alignment(
        true_x, true_y, true_yaw, pts, overlay_path=OUT_DIR / "aligned.png"
    )
    assert chk_ok.verdict == "aligned", chk_ok
    assert chk_ok.reported.hit_20cm >= 0.90, chk_ok.reported
    assert chk_ok.reported.distinctive is True, chk_ok.reported
    assert chk_ok.drift_m <= 0.15 and chk_ok.drift_deg <= 2.0, chk_ok
    im = Image.open(OUT_DIR / "aligned.png")
    assert im.size == (1050, 520), im.size
    print(f"  ✅ 2F 咖啡廳 room_202 對齊測試：verdict={chk_ok.verdict}, hit20={chk_ok.reported.hit_20cm*100:.1f}%, drift={chk_ok.drift_m:.2f}m/{chk_ok.drift_deg:.1f}°")

    # 2. 注入大幅偏移 (+1.6 m, -0.9 m, +18°) → misaligned 且局部搜尋可找回正確位姿
    chk_bad = matcher.check_alignment(
        true_x + 1.6, true_y - 0.9, true_yaw + 18.0, pts, overlay_path=OUT_DIR / "drifted.png"
    )
    assert chk_bad.verdict == "misaligned", chk_bad
    assert chk_bad.reported.hit_20cm < 0.45, chk_bad.reported
    rec_err_m = math.hypot(chk_bad.best_local.x - true_x, chk_bad.best_local.y - true_y)
    rec_err_deg = abs((chk_bad.best_local.yaw_deg - true_yaw + 180) % 360 - 180)
    assert rec_err_m <= 0.15 and rec_err_deg <= 2.5, (chk_bad.best_local, rec_err_m, rec_err_deg)
    print(f"  ✅ 注入偏移 (+1.6m, -0.9m, +18°)：正確判 misaligned（hit20={chk_bad.reported.hit_20cm*100:.1f}%），局部搜尋找回誤差 {rec_err_m:.2f}m/{rec_err_deg:.1f}°")

    # 3. 點數過少 → inconclusive
    chk_few = matcher.check_alignment(true_x, true_y, true_yaw, pts[:30])
    assert chk_few.verdict == "inconclusive", chk_few
    print("  ✅ 有效點數過少（30 < 150）→ 正確判 inconclusive")

    # 4. extract_local_points 往返測試
    grid = _make_grid_from_base_pts(pts, 12.0, -4.0, 1.2)
    pts2 = extract_local_points(grid, (12.0, -4.0, 1.2), min_range_m=0.4, max_range_m=7.0)
    chk_rt = matcher.check_alignment(true_x, true_y, true_yaw, pts2)
    assert chk_rt.verdict == "aligned" and chk_rt.reported.hit_20cm >= 0.90, chk_rt
    print(f"  ✅ OccupancyGrid (odom) → base_link 還原與比對一致（{pts2.shape[0]} 點，hit20={chk_rt.reported.hit_20cm*100:.1f}%）")

    # 5. 回歸：home 平行牆高貼合保底（2026-12-09 實車：rep 貼牆 89.4%/0.07m，即使局部搜尋滑去 1.06m 平行牆 97.1% 仍應判 aligned）
    home_x, home_y, home_yaw = 7.53, -7.65, 81.8
    home_pts = _sample_map_walls_in_base(matcher, home_x, home_y, home_yaw)
    orig_search = matcher.local_search
    try:
        matcher.local_search = lambda *a, **kw: matcher.score(6.83, -8.45, 58.8, home_pts).model_copy(
            update={"hit_20cm": 0.971, "mean_dist_m": 0.053}
        )
        chk_home = matcher.check_alignment(home_x, home_y, home_yaw, home_pts)
        assert chk_home.verdict == "aligned" and chk_home.drift_m > 0.9, chk_home
        print(f"  ✅ 回歸 home 已貼牆保底：rep hit20={chk_home.reported.hit_20cm*100:.1f}%/mean={chk_home.reported.mean_dist_m:.2f}m，即使 best 滑到 {chk_home.drift_m:.2f}m 仍判 aligned")
    finally:
        matcher.local_search = orig_search

    # 6. 回歸：tables 可移動桌椅區（2026-12-09 實車：hit20 約 41.5%、偏移 0.11m/1.0°、gain < 10% → 走動椅區分支仍判 aligned）
    rng = np.random.default_rng(7)
    base_wall = _sample_map_walls_in_base(matcher, true_x, true_y, true_yaw)
    keep_n = min(150, base_wall.shape[0])
    wall_sub = base_wall[rng.choice(base_wall.shape[0], keep_n, replace=False)]
    # 混入 200 個隨機散落在開闊地帶（離牆 > 0.35m）的動椅雜訊點，讓真實 hit20 落在 ~40–48%
    cand_noise = rng.uniform(-5.5, 5.5, size=(1200, 2))
    r_n = np.hypot(cand_noise[:, 0], cand_noise[:, 1])
    cand_noise = cand_noise[(r_n >= 0.6) & (r_n <= 6.0)]
    yr_r = math.radians(true_yaw)
    mx = true_x + math.cos(yr_r) * cand_noise[:, 0] - math.sin(yr_r) * cand_noise[:, 1]
    my = true_y + math.sin(yr_r) * cand_noise[:, 0] + math.cos(yr_r) * cand_noise[:, 1]
    ix = np.floor((mx - matcher.ox) / matcher.res).astype(np.int32)
    iy = (matcher.h - 1) - np.floor((my - matcher.oy) / matcher.res).astype(np.int32)
    inb = (ix >= 0) & (ix < matcher.w) & (iy >= 0) & (iy < matcher.h)
    far_pts = cand_noise[inb][matcher.dist_m[iy[inb], ix[inb]] >= 0.35][:210]
    tables_pts = np.vstack([wall_sub, far_pts])
    chk_tables = matcher.check_alignment(true_x, true_y, true_yaw, tables_pts)
    assert 0.35 <= chk_tables.reported.hit_20cm <= 0.50, chk_tables
    assert chk_tables.verdict == "aligned", chk_tables
    print(f"  ✅ 回歸 tables 動椅區：hit20={chk_tables.reported.hit_20cm*100:.1f}%, drift={chk_tables.drift_m:.2f}m → 正確判 aligned")

    # 7. compare_poses 雙候選同幀 PK 與對照疊圖
    cur_s, cand_s, cmp_png = matcher.compare_poses(
        (true_x + 1.6, true_y - 0.9, true_yaw + 18.0),
        (true_x, true_y, true_yaw),
        pts,
        overlay_path=OUT_DIR / "compare.png",
    )
    assert cand_s.hit_20cm > cur_s.hit_20cm + 0.40 and cmp_png and Path(cmp_png).exists(), (cur_s, cand_s, cmp_png)
    print(f"  ✅ compare_poses 同幀 PK 通過：Current={cur_s.hit_20cm*100:.1f}% vs cuVGL={cand_s.hit_20cm*100:.1f}%，已產出對照圖")


async def test_readonly_skill_e2e() -> None:
    matcher = WallMatcher(MAP_YAML)
    fake, server, task = await serve(PORT)
    fake.x, fake.y, fake.yaw = 0.05, -0.05, 2.0
    try:
        async with Ros2Backend(url=URL) as be:
            be.cfg["relocalization"]["wall_match"]["output_dir"] = str(OUT_DIR)
            await asyncio.sleep(1.5)
            ob = fake.odom_to_base()
            pts = _sample_map_walls_in_base(matcher, fake.x, fake.y, fake.yaw)
            grid_msg = _make_grid_from_base_pts(pts, ob[0], ob[1], ob[2])

            async def publisher():
                for _ in range(20):
                    await fake.broadcast("/nvblox_node/static_occupancy_grid", grid_msg)
                    await asyncio.sleep(0.15)

            pub_task = asyncio.create_task(publisher())
            skills = RobotSkills(be, dry_run=False, log=lambda *a: None)
            try:
                raw = await skills.call("check_localization_alignment", {})
            finally:
                pub_task.cancel()
                await asyncio.gather(pub_task, return_exceptions=True)

            res = json.loads(raw)
            assert res["verdict"] == "aligned", res
            assert res["pose_modified"] is False, res
            assert res["overlay_path"] and Path(res["overlay_path"]).exists(), res

            # 驗證附圖已進 pending_images（UI 與 LLM 皆看得到）
            imgs = skills.take_images()
            assert len(imgs) == 1 and Path(imgs[0]).exists(), imgs

            # 驗證完全唯讀：零 /initialpose、零 VGL 觸發、零導航、零速度指令，且已退訂 grid topic
            forbidden = {"/initialpose", "/visual_localization/trigger_localization", "/goal_pose", "/cmd_vel"}
            sent_forbidden = [t for t, _ in fake.received if t in forbidden]
            assert not sent_forbidden, f"read-only skill published forbidden topics: {sent_forbidden}"
            assert "/nvblox_node/static_occupancy_grid" not in be.ros._subscribed, "grid topic was not unsubscribed!"
            print(f"  ✅ 唯讀 skill（check_localization_alignment）端對端通過：verdict={res['verdict']}、已附疊圖、零位姿改動、已自動退訂 grid")
    finally:
        task.cancel()
        server.close()
        await server.wait_closed()


def main() -> None:
    test_exact_edt()
    test_cafe_geometry()
    asyncio.run(test_readonly_skill_e2e())
    print("全部通過")


if __name__ == "__main__":
    main()

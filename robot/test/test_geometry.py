"""geometry.py 的單元測試（純數學，不用 ROS、不用 LLM）。

執行：uv run python -m robot.test.test_geometry
"""
import math

from robot.geometry import (CameraIntrinsics, CameraMount, Pose2D, base_to_map, optical_to_base,
                            pixel_to_map_goal, pixel_to_optical, robust_depth, scale_pixel, standoff_goal)

K = CameraIntrinsics(fx=400, fy=400, cx=320, cy=240, width=640, height=480)
MOUNT = CameraMount.level(0.30, 0.0, 0.50)        # 車子中心前 0.30 m、高 0.50 m，水平朝前
ROBOT = Pose2D(10.0, 5.0, math.radians(90))        # 車子在 map (10, 5)，面向 +y


def close(a, b, tol=1e-3):
    return all(abs(x - y) < tol for x, y in zip(a, b))


def check(name, ok, detail=""):
    assert ok, f"{name} 失敗 {detail}"
    print(f"  ✅ {name}")


# ① 針孔模型：講解裡的例子
p = pixel_to_optical(380, 260, 2.5, K)
check("① 像素 → 相機座標 (0.375 右, 0.125 下, 2.5 前)", close(p, (0.375, 0.125, 2.5)), p)
check("① 畫面正中央 → 正前方", close(pixel_to_optical(320, 240, 3.0, K), (0, 0, 3.0)))

# ② 相機 → 車子：軸向轉換
b = optical_to_base(p, MOUNT)
check("② 相機 → 車子 (前 2.8, 左 -0.375, 上 0.375)", close(b, (2.8, -0.375, 0.375)), b)
check("② 畫面右邊的點 → 車子右邊（左為負）", optical_to_base((1, 0, 0), CameraMount.level(0, 0, 0))[1] < 0)
check("② 畫面下方的點 → 車子下方", optical_to_base((0, 1, 0), CameraMount.level(0, 0, 0))[2] < 0)

# ② 相機往下傾 20°：正中央深度 2 m 的點 → 前 0.30+2cos20、高 0.50-2sin20
tilted = optical_to_base((0, 0, 2.0), CameraMount.level(0.30, 0, 0.50, pitch_down_deg=20))
exp = (0.30 + 2 * math.cos(math.radians(20)), 0.0, 0.50 - 2 * math.sin(math.radians(20)))
check("② 相機往下傾 20° 時前方距離和高度正確", close(tilted, exp), (tilted, exp))

# ② 從 /tf_static 的 transform 建立，結果要跟 level() 一樣
m = MOUNT
from_tf = CameraMount.from_transform({"translation": {"x": m.x, "y": m.y, "z": m.z},
                                      "rotation": {"x": m.qx, "y": m.qy, "z": m.qz, "w": m.qw}})
check("② from_transform 與 level 一致", close(optical_to_base(p, from_tf), b))

# ③ 車子 → 地圖
mp = base_to_map(2.8, -0.375, ROBOT)
check("③ 車子 → 地圖 (10.375, 7.8)", close(mp, (10.375, 7.8)), mp)
check("③ 車子朝 0° 時只是平移", close(base_to_map(1, 2, Pose2D(3, 4, 0)), (4, 6)))
check("③ 車子朝 180° 時前方變成 -x", close(base_to_map(1, 0, Pose2D(0, 0, math.pi)), (-1, 0)))

# ④ 停車點
g = standoff_goal(2.8, -0.375)
check("④ 停車點 (2.205, -0.295, -7.63°)", close((g.x, g.y, g.yaw_deg), (2.205, -0.295, -7.63), 1e-2), g)
check("④ 停車點到物體剛好 0.6 m", abs(math.dist((g.x, g.y), (2.8, -0.375)) - 0.6) < 1e-9)
try:
    standoff_goal(0.4, 0.1)
    raise AssertionError("太近應該拒絕")
except ValueError:
    check("④ 物體已在 0.6 m 內時拒絕", True)

# 深度：破洞和背景
depth = [[0.0] * 640 for _ in range(480)]
for r in range(200, 320):
    for c in range(330, 430):
        depth[r][c] = 2.5 if (r + c) % 7 else float("nan")   # 物體 2.5 m，夾雜 NaN
for r in range(200, 320):
    for c in range(330, 340):
        depth[r][c] = 8.0                                     # 框邊緣混到背景牆
check("深度：忽略 0 / NaN 和框邊緣背景，取到 2.5 m", robust_depth(depth, (330, 200, 430, 320)) == 2.5)
try:
    robust_depth([[0.0] * 640 for _ in range(480)], (330, 200, 430, 320))
    raise AssertionError("全是破洞應該拒絕")
except ValueError:
    check("深度：框裡沒有有效深度時拒絕", True)

# 縮放：VLM 看 1254x749，原圖 1280x720
check("縮放：像素換回原始解析度", close(scale_pixel(627, 374.5, (1254, 749), (1280, 720)), (640, 360)))

# 全部串起來：框中心 (380, 260)，深度 2.5 m
depth = [[2.5] * 640 for _ in range(480)]
og = pixel_to_map_goal((360, 240, 400, 280), depth, K, MOUNT, ROBOT)
check("全流程：物體在 map (10.375, 7.8)", close(og.object_map, (10.375, 7.8)), og)
check("全流程：停車點 map (10.295, 7.205)、朝向 82.37°",
      close((og.goal_map.x, og.goal_map.y, og.goal_map.yaw_deg), (10.295, 7.205, 82.37), 1e-2), og.goal_map)
print("全部通過")

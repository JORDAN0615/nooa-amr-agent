"""「看到東西就走過去」的測試（假 Perceptor 送彩色、深度、CameraInfo、/tf_static；模型換成照劇本回答的假的）。

執行：uv run python -m robot.test.test_object_nav
"""
import asyncio
import math

from robot.backend import RobotError
from robot.fake_rosbridge import serve
from robot.geometry import CameraIntrinsics, CameraMount, base_pose_to_map, optical_to_base, pixel_to_optical, \
    standoff_goal, Pose2D
from robot.object_nav import Target, color_box_to_depth, go_to_object
from robot.ros2_backend import Ros2Backend, select_camera

PORT = 9195
URL = f"ws://127.0.0.1:{PORT}"
X0, Y0, H0 = 1.0, -0.3, 30.0
HEALTH_OK = {"reason": "ok", "tilt": 0.4, "localized": "True"}


class Say:
    def __init__(self, target: Target):
        self.t, self.calls = target, 0

    async def locate(self, image_path, target, width, height):
        self.calls += 1
        assert image_path.exists() and (width, height) == (640, 360), (image_path, width, height)
        return self.t


def box(*b):
    return Say(Target(found=True, bbox=list(b), reason="test"))


def expected(fake, bbox, z):
    """跟程式無關的算法：彩色鏡頭射線 × 深度 → 車子 → map；停車點往回退 0.6 m。"""
    Kc = CameraIntrinsics(*fake.color_k, fake.cam_w, fake.cam_h)
    u, v = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    fwd, left, up = optical_to_base(pixel_to_optical(u, v, z, Kc), CameraMount.level(*fake.color_mount))
    robot = Pose2D(X0, Y0, math.radians(H0))
    return (fwd, left, up), base_pose_to_map(standoff_goal(fwd, left, 0.6), robot)


async def expect_error(coro, contains):
    try:
        await coro
    except RobotError as e:
        assert contains in str(e), e
        return str(e)
    raise AssertionError(f"expected RobotError containing {contains!r}")


def goals(fake):
    return [m for t, m in fake.received if t == "/goal_pose"]


async def main():
    fake, server, task = await serve(PORT)
    fake.x, fake.y, fake.yaw = X0, Y0, H0
    fake.set_reported(*fake.true_pose())
    log = lambda *a: None
    try:
        async with Ros2Backend(url=URL) as be:
            select_camera(be.cfg, "orbbec_front")        # 這裡測的是 Orbbec「彩色和深度兩顆鏡頭沒對齊」的換算
            be.cfg["object_nav"]["image_dir"] = "runs/test_object_images"
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(1.5)

            # 0. 相機安裝位置從 /tf_static 讀到（不是用設定檔的備用值）
            tf = be.static_transform("base_link", "front_upper_window_color_optical_frame")
            assert tf and abs(tf["translation"]["y"] + 0.024) < 1e-9, tf
            print("  ✅ 相機安裝位置從 /tf_static 讀到（3D，含 optical 旋轉）")

            # 1. 只算不走：深度 2 m、框在畫面中央 → 物體在正前方約 2.25 m，停車點往回 0.6 m
            b = (300, 160, 340, 200)
            fix = await go_to_object(be, box(*b), "red box", go=False, log=log)
            (ef, el, eu), eg = expected(fake, b, 2.0)
            assert abs(fix.depth_m - 2.0) < 1e-6, fix.depth_m
            assert math.dist(fix.object_base[:2], (ef, el)) < 0.01 and abs(fix.object_base[2] - eu) < 0.01, fix
            assert math.dist((fix.goal.x, fix.goal.y), (eg.x, eg.y)) < 0.01, (fix.goal, eg)
            assert abs(math.degrees(fix.goal.yaw) - eg.yaw_deg) < 0.5
            assert goals(fake) == [], "dry run must not send a goal"
            assert fix.image.with_suffix(".json").exists()
            print(f"  ✅ 只算不走：物體在車前 {ef:.2f} m，停車點 ({eg.x:.2f}, {eg.y:.2f}, {eg.yaw_deg:.0f}°)，沒送目標")

            # 2. 偏左上的物體 3 m、背景牆 6 m：彩色框要換算到深度圖上對的位置，才不會取到牆
            b = (60, 60, 160, 140)
            Kc = CameraIntrinsics(*fake.color_k, 640, 360)
            Kd = CameraIntrinsics(*fake.depth_k, 640, 360)
            dx1, dy1, dx2, dy2 = color_box_to_depth(b, Kc, Kd, 0.024, 0.0, 3.0)
            fake.set_depth(lambda u, v: 3000 if dx1 <= u <= dx2 and dy1 <= v <= dy2 else 6000)
            fix = await go_to_object(be, box(*b), "box on the left", go=False, log=log)
            (ef, el, eu), eg = expected(fake, b, 3.0)
            assert abs(fix.depth_m - 3.0) < 1e-6, fix.depth_m
            assert el > 0.5 and math.dist((fix.goal.x, fix.goal.y), (eg.x, eg.y)) < 0.01, (fix, eg)
            print(f"  ✅ 偏左的物體：深度取到物體（3 m）不是牆（6 m），物體在左 {el:.2f} m")

            # 3. 兩個鏡頭的左右差：2 m 時約差 fx·0.024/2 px
            a = color_box_to_depth((300, 160, 340, 200), Kc, Kd, 0.024, 0.0, 2.0)
            n = color_box_to_depth((300, 160, 340, 200), Kc, Kd, 0.024, 0.0, None)
            assert abs((a[0] - n[0]) - 311.7 * 0.024 / 2) < 1e-6, (a, n)
            print("  ✅ 彩色 → 深度的像素換算有算進兩個鏡頭 2.4 cm 的距離")

            # 4. 走過去：送一個目標，到達後車子停在停車點、面向物體
            fake.set_depth(lambda u, v: 2000)
            fix = await go_to_object(be, box(300, 160, 340, 200), "red box", go=True, log=log)
            assert len(goals(fake)) == 1
            assert math.dist((fake.x, fake.y), (fix.goal.x, fix.goal.y)) < 0.06, (fake.x, fake.y, fix.goal)
            assert abs((fake.yaw - fix.goal.yaw_deg + 180) % 360 - 180) < 1.0, (fake.yaw, fix.goal.yaw_deg)
            print(f"  ✅ 走過去：送出 1 個目標，到達 ({fake.x:.2f}, {fake.y:.2f})，面向物體")
            fake.x, fake.y, fake.yaw = X0, Y0, H0
            fake.set_reported(*fake.true_pose())
            be.reset_drift_history()
            await asyncio.sleep(1.0)
            n_goals = len(goals(fake))

            # 5. 擋下來、車子不動的情況
            await expect_error(go_to_object(be, Say(Target(found=False, reason="no forklift")), "forklift",
                                            log=log), "Cannot see")
            fake.set_depth(lambda u, v: 0)
            await expect_error(go_to_object(be, box(300, 160, 340, 200), "black box", log=log), "No usable depth")
            fake.set_depth(lambda u, v: 8000)
            await expect_error(go_to_object(be, box(300, 160, 340, 200), "far box", log=log), "away")
            fake.set_depth(lambda u, v: 300)
            await expect_error(go_to_object(be, box(300, 160, 340, 200), "close box", log=log), "away")
            fake.set_depth(lambda u, v: 2000)
            await expect_error(go_to_object(be, box(300, 0, 340, 4), "tiny", log=log), "too small")
            await expect_error(go_to_object(be, box(300, -400, 340, -300), "outside", log=log), "too small")
            # 框在畫面最上緣、深度 4.5 m → 物體離地約 2.6 m，不合理
            fake.set_depth(lambda u, v: 4500)
            await expect_error(go_to_object(be, box(300, 0, 340, 20), "ceiling", log=log), "above the floor")
            assert len(goals(fake)) == n_goals
            print("  ✅ 看不到、沒深度、太遠、太近、框太小或在畫面外、高度不合理 → 不送目標")

            # 6. 拍照時車子在動 → 這組照片不算
            fake.set_depth(lambda u, v: 2000)
            fake.depth_moving = True
            await expect_error(go_to_object(be, box(300, 160, 340, 200), "red box", log=log), "moved")
            fake.depth_moving = False
            fake.yaw = H0
            await asyncio.sleep(0.5)
            print("  ✅ 拍照時車子在動 → 不用這組照片、不送目標")

            # 7. 定位不健康 → 不拍、不算、不走
            fake.health = {"reason": "unlocalized", "tilt": 0.4, "localized": "True"}   # jump 現在先只靠輪子（test_wheel_only）
            await asyncio.sleep(1.2)
            s = Say(Target(found=True, bbox=[300, 160, 340, 200], reason="x"))
            await expect_error(go_to_object(be, s, "red box", log=log), "not healthy")
            assert s.calls == 0 and len(goals(fake)) == n_goals
            print("  ✅ 定位不健康 → 不問模型、不送目標")

            # 8. 前方 ZED：彩色和深度同一個 frame（registered），深度用 compressedDepth（32FC1 量化 PNG、有破洞）
            import numpy as np
            from robot.ros2_backend import decode_compressed_depth, encode_compressed_depth
            m = np.array([[2.0, np.nan, 0.5], [7.25, 0.0, np.inf]], dtype=np.float32)
            arr, w, h, scale = decode_compressed_depth(encode_compressed_depth(m))
            d = np.frombuffer(arr.tobytes(), dtype=np.float32).reshape(h, w)
            assert (w, h, scale) == (3, 2, 1.0) and np.isnan(d[0, 1]) and np.isnan(d[1, 1]) and np.isnan(d[1, 2])
            assert abs(d[0, 0] - 2.0) < 0.002 and abs(d[0, 2] - 0.5) < 0.001 and abs(d[1, 0] - 7.25) < 0.01, d
            fake.health = HEALTH_OK
            await asyncio.sleep(1.2)
            select_camera(be.cfg, "zed_front")
            fake.set_depth(lambda u, v: 0 if (u + v) % 7 == 0 else 2000)    # 有破洞（NaN）也要算得出來
            b = (300, 160, 340, 200)
            fix = await go_to_object(be, box(*b), "red box", go=False, log=log)
            Kd = CameraIntrinsics(*fake.depth_k, fake.cam_w, fake.cam_h)
            u, v = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            ef, el, eu = optical_to_base(pixel_to_optical(u, v, 2.0, Kd), CameraMount.level(*fake.depth_mount))
            assert abs(fix.depth_m - 2.0) < 0.002, fix.depth_m
            assert math.dist(fix.object_base[:2], (ef, el)) < 0.01 and abs(fix.object_base[2] - eu) < 0.01, fix
            assert len(goals(fake)) == n_goals
            print("  ✅ 前方 ZED：compressedDepth（32FC1、有破洞）解得出深度；彩色和深度同一個 frame → 物體位置正確")
        print("全部通過")
    finally:
        task.cancel()
        server.close()


asyncio.run(main())

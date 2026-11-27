"""停車點：物體在桌上、架上時，正前方停不了，要在周圍找車身放得下、Nav2 開得到的點。
也測「Nav2 一直規劃不出路」時要提早停，不要等滿逾時（2026-11-27 黃色杯子：43 s 一動不動）。

執行：uv run python -m robot.test.test_parking
"""
import asyncio
import math
import time

from robot.backend import RobotError
from robot.fake_rosbridge import serve
from robot.geometry import Pose2D
from robot.object_nav import Target, go_to_object
from robot.parking import DEFAULTS, Grid, candidates, footprint_clear
from robot.ros2_backend import Ros2Backend

PORT = 9212
X0, Y0, H0 = 1.0, -0.3, 30.0


class Say:
    async def locate(self, image_path, target, width, height):
        return Target(found=True, bbox=[300, 160, 340, 200], reason="test")


async def expect_error(coro, contains):
    try:
        await coro
    except RobotError as e:
        assert contains in str(e), e
        return str(e)
    raise AssertionError(f"expected RobotError containing {contains!r}")


def goals(fake):
    return [m for t, m in fake.received if t == "/goal_pose"]


def unit():
    # 10 m × 10 m 的空地，中間一張 1 m × 1 m 的桌子（值 100），外圍 inscribed（99）
    n, r = 100, 0.1
    data = [0] * (n * n)
    for j in range(n):
        for i in range(n):
            x, y = (i + 0.5) * r, (j + 0.5) * r
            if 4.5 <= x <= 5.5 and 4.5 <= y <= 5.5:
                data[j * n + i] = 100
            elif 4.2 <= x <= 5.8 and 4.2 <= y <= 5.8:
                data[j * n + i] = 99
    g = Grid(n, n, r, 0.0, 0.0, data)
    fp, cfg = DEFAULTS["footprint"], {**DEFAULTS}
    assert not footprint_clear(g, Pose2D(5.0, 4.1, math.pi / 2), fp, 0.05, 100)   # 車頭插進桌子
    assert footprint_clear(g, Pose2D(5.0, 4.0, math.pi / 2), fp, 0.05, 100)       # 只碰到 inscribed：跟 Nav2 一樣算可以
    assert not footprint_clear(g, Pose2D(5.0, 4.0, math.pi / 2), fp, 0.05, 99)
    assert not footprint_clear(g, Pose2D(0.2, 5.0, 0.0), fp, 0.05, 100)           # 車尾超出地圖 = 未知
    c = candidates((5.0, 5.0), (5.0, 0.0), 0.6, cfg)
    assert abs(c[0].x - 5.0) < 1e-9 and abs(c[0].y - 4.4) < 1e-9 and abs(c[0].yaw - math.pi / 2) < 1e-9, c[0]
    print("  ✅ 第一個候選 = 原本的正前方 0.6 m、面向物體；車身外框碰到桌子或地圖外就不要")


async def main():
    unit()
    fake, server, task = await serve(PORT)
    log = lambda *a: None

    async def reset():
        fake.x, fake.y, fake.yaw = X0, Y0, H0
        fake.set_reported(*fake.true_pose())
        be.reset_drift_history()
        await asyncio.sleep(1.0)

    try:
        async with Ros2Backend(url=f"ws://127.0.0.1:{PORT}") as be:
            be.cfg["object_nav"]["image_dir"] = "runs/test_object_images"
            await be.start_cuvslam()
            await be.start_nvblox()
            await reset()
            fake.set_depth(lambda u, v: 2000)

            # 0. 沒有障礙物：停車點跟以前一樣是正前方 0.6 m
            fix = await go_to_object(be, Say(), "cup", go=False, log=log)
            ox, oy = fix.object_map
            d = math.dist((fix.goal.x, fix.goal.y), (ox, oy))
            assert abs(d - 0.6) < 0.02, d
            print(f"  ✅ 周圍沒障礙物 → 正前方 0.6 m（物體在 map ({ox:.2f}, {oy:.2f})）")

            # 1. 物體在一張小桌子上：正前方 0.6 m 會碰到桌子 → 往外找，車子開到、沒碰桌子
            fake.obstacles = [(ox - 0.25, oy - 0.25, ox + 0.25, oy + 0.25)]
            await asyncio.sleep(0.6)
            n0 = len(goals(fake))
            fix = await go_to_object(be, Say(), "cup", go=True, log=log)
            g = fix.goal
            assert len(goals(fake)) == n0 + 1
            assert math.dist((g.x, g.y), (ox, oy)) > 0.65, g          # 不是原本正前方 0.6 m 那個點
            grid = Grid.from_msg(fake.costmap_msg())
            assert footprint_clear(grid, g, DEFAULTS["footprint"], 0.0, 100), g
            assert math.dist((fake.x, fake.y), (g.x, g.y)) < 0.06
            heading = math.atan2(oy - g.y, ox - g.x)
            assert abs((math.degrees(heading - g.yaw) + 180) % 360 - 180) < 1.0
            print(f"  ✅ 物體在桌上 → 停在 {math.dist((g.x, g.y), (ox, oy)):.2f} m 外、車身沒碰桌子、面向物體，"
                  "車子開到了")
            await reset()

            # 2. 第一個空位規劃不到（例如被圍住）→ 規劃器說不行就換下一個
            fake.path_checks.clear()
            fake.unreachable = [(g.x - 0.2, g.y - 0.2, g.x + 0.2, g.y + 0.2)]
            fix = await go_to_object(be, Say(), "cup", go=False, log=log)
            assert len(fake.path_checks) >= 2 and math.dist((fix.goal.x, fix.goal.y), (g.x, g.y)) > 0.2
            print(f"  ✅ 空位規劃不到 → 問了規劃器 {len(fake.path_checks)} 次，換到開得到的點")
            fake.unreachable = []

            # 3. 大桌子：周圍 1.2 m 內都停不下 → 不送目標，說清楚原因
            fake.obstacles = [(ox - 1.1, oy - 1.1, ox + 1.1, oy + 1.1)]
            await asyncio.sleep(0.6)
            n0 = len(goals(fake))
            e = await expect_error(go_to_object(be, Say(), "cup", go=True, log=log), "No place to park")
            assert len(goals(fake)) == n0 and "Found 'cup'" in e
            print("  ✅ 周圍都停不下 → 不送目標，回報「找到了但附近沒地方停」")

            # 4. 拿不到 costmap → 不盲目送點
            fake.obstacles, fake.costmap_alive = [], False
            await expect_error(go_to_object(be, Say(), "cup", go=True, log=log), "Cannot check where to park")
            assert len(goals(fake)) == n0
            fake.costmap_alive = True
            print("  ✅ 拿不到 costmap → 不送目標")

            # 5. 直接送一個在障礙物裡的點：Nav2 一直規劃不出路 → 約 1 s 就停，不等 30 幾秒
            fake.obstacles = [(4.0, 2.0, 5.0, 3.0)]
            t0 = time.monotonic()
            await expect_error(be.navigate_pose(4.5, 2.5, 0.0), "cannot find a path")
            dt = time.monotonic() - t0
            assert dt < 5, dt
            assert list(fake.goals.values())[-1] == 5          # 5 = CANCELED
            await expect_error(be.navigate_pose(4.5, 2.5, 0.0), "already failed")
            print(f"  ✅ 規劃器連續找不到路 → {dt:.1f} s 就取消並回報，同一點不再送")
        print("全部通過")
    finally:
        task.cancel()
        server.close()


asyncio.run(main())

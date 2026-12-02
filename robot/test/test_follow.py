"""跟隨人：follow_core 的規則（車上會跑的同一份）＋ Mac 端（後端、agent 技能、說「停」）＋ 假的車上節點。

不用真車、不用 LLM。車上的 yolo_ros 用 fake.people（編號 → map 位置）代替。

執行：uv run python -m robot.test.test_follow
"""
import asyncio
import math
import time

from robot.agent import OperatorAction, RobotAgent, RobotSkills
from robot.backend import RobotError
from robot.fake_rosbridge import serve
from robot.follow_core import FollowController, Person, base_to_map, follow_goal
from robot.ros2_backend import Ros2Backend

PORT = 9213


def A(skill, **kw):
    return OperatorAction(skill=skill, reason=kw.pop("reason", "test"), **kw)


class Script:
    def __init__(self, *actions):
        self.actions = list(actions)

    async def next_action(self, obs, rules=""):
        return self.actions.pop(0) if self.actions else A("finish", message="script ended")


async def expect_error(coro, contains):
    try:
        await coro
    except RobotError as e:
        assert contains in str(e), e
        return str(e)
    raise AssertionError(f"expected RobotError containing {contains!r}")


def unit_legs():
    import numpy as np
    from robot.follow_core import legs_point
    k = (745.7, 745.7, 1001.2, 572.7)                     # 真車 ZED 1920x1200 的內參
    d = np.full((1200, 1920), 6.0, dtype=np.float32)       # 背景走道 6 m
    box = (900, 300, 1100, 900)                            # 人：框 200x600
    d[630:840, 940:1000] = 2.0                             # 左腳 2 m
    d[630:840, 1000:1040] = 6.0                            # 兩腳中間看到背景
    d[630:840, 1040:1060] = 2.05                           # 右腳
    d[700:720, 950:990] = np.nan                           # 深度破洞
    x, y, z = legs_point(d, box, k)
    assert abs(z - 2.0) < 0.06 and abs(x - (1000 - k[2]) / k[0] * z) < 0.02, (x, y, z)
    assert legs_point(np.full((1200, 1920), np.nan, dtype=np.float32), box, k) is None
    assert legs_point(d, (1900, 1190, 1910, 1199), k) is None   # 框太小（像素不夠）
    print(f"  ✅ 腳那塊的深度：兩腳 2 m、中間背景 6 m、有破洞 → {z:.2f} m；沒深度或框太小 → None")


def unit():
    x, y = base_to_map(2.0, 1.0, (1.0, 1.0, math.pi / 2))
    assert abs(x - 0.0) < 1e-9 and abs(y - 3.0) < 1e-9, (x, y)
    g, moving = follow_goal((0, 0, 0), (3.0, 0.0), 1.0, 0.8)
    assert moving and abs(g.x - 2.0) < 1e-9 and abs(g.y) < 1e-9 and abs(g.yaw) < 1e-9
    g, moving = follow_goal((0, 0, 0), (0.0, 0.6), 1.0, 0.8)
    assert not moving and (g.x, g.y) == (0, 0) and abs(g.yaw - math.pi / 2) < 1e-9
    print("  ✅ base_link → map；目標在人後方 1 m、朝向人；太近就原地轉向、不前進")

    P = lambda i, x, y, t: {i: Person(i, x, y, t)}
    R = (0.0, 0.0, 0.0)
    K = {"standoff_m": 1.0}                    # 下面這些情境用 1 m 算比較好讀；預設 3 m 另外測
    c = FollowController()
    c.start(0.0, "r", 1, P(1, 5, 0, 0.0), R)
    t = c.step(0.1, R, P(1, 5, 0, 0.1))
    assert t.state == "following" and abs(t.goal.x - 4.08) < 1e-9, t      # 預設：中心到人 0.92 m（車頭 0.5 m）
    assert c.step(0.2, R, P(1, 0.85, 0, 0.2)).state == "holding"            # 0.92 m 內：原地等、面向他
    print("  ✅ 預設跟在人後方：車頭離人 0.5 m（中心 0.92 m）；比這近就原地等")
    R = (0.0, 0.0, 0.0)
    c = FollowController(K)
    assert c.start(0.0, "r", 2, P(1, 3, 0, 0.0), R).state == "not_found"
    assert "in view: [1]" in c.reason
    assert c.start(0.0, "r", 1, P(1, 9, 0, 0.0), R).state == "not_found" and "too far" in c.reason
    print("  ✅ 編號不在畫面裡、或太遠 → 不跟，說明看到哪些人")

    c = FollowController(K)
    c.start(0.0, "r", 1, P(1, 3, 0, 0.0), R)
    t = c.step(0.1, R, P(1, 3, 0, 0.1))
    assert t.state == "following" and t.goal and abs(t.goal.x - 2.0) < 1e-9
    assert c.step(0.2, R, P(1, 3.05, 0, 0.2)).goal is None           # 只動 5 cm：不發新目標
    assert c.step(0.3, R, P(1, 3.3, 0, 0.3)).goal is not None
    t = c.step(1.5, R, {})                                              # 不見了：開到他最後出現的地方
    assert t.state == "searching" and t.goal is not None, t
    for k in range(1, 9):
        c.keepalive(1.5 + k, "r")
        assert c.step(1.5 + k, R, {}).state == "searching"
    c.keepalive(10.4, "r")
    t = c.step(10.4, R, {})
    assert t.done and t.state == "lost" and "(3.30, 0.00)" in t.reason, t
    print("  ✅ 人在走就更新目標（動太少不發）；不見了就去他最後的位置找；超過 10 s → lost，回報最後位置")

    # 轉彎：人往 +y 走、在 (3, 1.2) 不見 → 目標在轉角後面（往 +y 多 1 m 再退 0.8 m），車頭朝 +y 那邊
    c = FollowController(K)
    c.start(0.0, "r", 1, P(1, 3, 0, 0.0), R)
    for k in range(1, 5):
        c.keepalive(k * 0.3, "r")
        c.step(k * 0.3, R, P(1, 3, 0.3 * k, k * 0.3))                 # 1 m/s 往 +y
    c.keepalive(2.0, "r")
    t = c.step(2.0, R, {})
    sx, sy = 3.0, 1.2 + 1.0
    d = math.hypot(sx, sy)
    assert t.state == "searching" and t.goal is not None, t
    assert math.dist((t.goal.x, t.goal.y), (sx * (d - 0.8) / d, sy * (d - 0.8) / d)) < 0.15, t.goal
    assert abs(t.goal.yaw - math.atan2(sy, sx)) < 0.1, t.goal
    print("  ✅ 轉彎不見：開到轉角後面（他走的方向多 1 m），車頭朝那邊")

    # 追蹤器換編號：預測位置附近冒出新編號 → 接著跟；跟隨期間一直在旁邊的人（others）不接
    c = FollowController(K)
    c.start(0.0, "r", 1, {**P(1, 3, 0, 0.0), **P(9, 3, 1.0, 0.0)}, R)
    c.keepalive(0.3, "r")
    c.step(0.3, R, {**P(1, 3, 0, 0.3), **P(9, 3, 1.0, 0.3)})          # 9 號跟 1 號同時出現
    c.keepalive(1.0, "r")
    t = c.step(1.0, R, P(9, 3, 0.5, 1.0))                              # 1 號不見、9 號在附近：不能接
    assert c.target == 1 and t.state == "searching", (c.target, t)
    c.keepalive(1.5, "r")
    t = c.step(1.5, R, {**P(9, 3, 0.5, 1.5), **P(12, 3.2, 0.1, 1.5)})   # 新編號 12 在 1 號附近：接
    assert c.target == 12 and c.switches == [(1, 12)] and t.state == "following", (c.target, c.switches, t)
    print("  ✅ 追蹤器換編號：附近的新編號接著跟；跟隨期間一直在旁邊的人不接")

    c = FollowController(K)
    c.start(0.0, "r", 1, P(1, 3, 0, 0.0), R)
    assert c.step(3.5, R, P(1, 3, 0, 3.5)).state == "keepalive"
    c = FollowController({**K, "max_duration_s": 2.0})
    c.start(0.0, "r", 1, P(1, 3, 0, 0.0), R, max_s=60)               # 要求 60 s 也只給 2 s
    c.keepalive(2.1, "r")
    assert c.step(2.1, R, P(1, 3, 0, 2.1)).state == "timeout"
    c = FollowController(K)
    c.start(0.0, "r", 1, P(1, 3, 0, 0.0), R)
    assert c.step(0.1, R, P(1, 3, 0, 0.1), False, "reason=jump").state == "localization"
    c = FollowController({**K, "bounds": {"x_min": -1, "x_max": 2.5, "y_min": -1, "y_max": 1}})
    c.start(0.0, "r", 1, P(1, 3, 0, 0.0), R)
    assert c.step(0.1, R, P(1, 3, 0, 0.1)).goal is not None          # 目標 (2, 0) 在範圍內
    assert c.step(0.2, R, P(1, 4, 0, 0.2)).state == "out_of_bounds"   # 目標 (3, 0) 超出
    c = FollowController(K)
    c.start(0.0, "r", 1, P(1, 3, 0, 0.0), R)
    assert c.stop().state == "stopped" and c.step(0.1, R, P(1, 3, 0, 0.1)).goal is None
    print("  ✅ Mac 沒送 keepalive、時間到（上限不能被拉長）、定位壞掉、超出範圍、被要求停 → 結束、不再發目標")


async def walk(fake, pid, vx, seconds):
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        x, y = fake.people[pid]
        fake.people[pid] = (x + vx * 0.1, y)
        await asyncio.sleep(0.1)


async def main():
    unit_legs()
    unit()
    fake, server, task = await serve(PORT, drive_speed=1.0)
    fake.follow.cfg["lost_timeout_s"] = 1.0
    fake.follow.cfg["search_timeout_s"] = 2.0
    log = lambda *a: None
    try:
        async with Ros2Backend(url=f"ws://127.0.0.1:{PORT}") as be:
            be.cfg["bounds"] = {"x_min": -5.0, "x_max": 20.0, "y_min": -10.0, "y_max": 10.0}
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(1.5)
            sk = RobotSkills(be, llm=None, locator=object(), log=log)

            # 1. 看到誰
            fake.people = {1: (2.0, 0.0), 2: (1.0, 2.0)}
            await asyncio.sleep(0.6)
            out = await sk.list_people()
            assert "person 1: 2.0 m away, straight ahead" in out and "person 2" in out and "left" in out, out
            print(f"  ✅ list_people：{out}")

            # 2. 跟著 1 號走 3 s，然後他不見了 → lost；車子跟上、停在他後方約 0.92 m（車頭 0.5 m）
            fake.people = {1: (2.0, 0.0)}
            follow = asyncio.create_task(sk.follow_person(1))
            await walk(fake, 1, 0.5, 3.0)
            px = fake.people[1][0]
            d = math.dist((fake.x, fake.y), fake.people[1])
            assert 0.8 < d < 1.3 and fake.x > 1.5, (fake.x, d)
            fake.people = {}
            out = await asyncio.wait_for(follow, 8)
            assert "ended: lost" in out and f"({px:.2f}, 0.00)" in out, out
            x_end = fake.x
            await asyncio.sleep(0.4)
            assert fake.x == x_end and fake.v == 0.0
            print(f"  ✅ 跟著走：人走到 x={px:.1f}，車子在他後方 {d:.2f} m；人不見 → {out[out.index('ended'):][:40]}…")

            # 3. 編號不在畫面裡 → 錯誤，車子不動
            fake.people = {3: (fake.x + 2, fake.y)}
            await expect_error(sk.follow_person(1), "not_found")
            print("  ✅ 要跟的編號不在 → 錯誤（說明看到的是 3 號），車子不動")

            # 4. 操作員說停（agent 層）：跟隨中斷、車上收到 stop
            be.new_mission()
            ag = RobotAgent(sk, Script(A("list_people"), A("follow_person", person_id=3)), {"log_dir": "runs/test_agent"},
                            log=log)
            turn = asyncio.create_task(ag.handle("跟著 3 號"))
            while not fake.follow.active:
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.5)
            ag.request_stop()
            r = await asyncio.wait_for(turn, 3)
            await asyncio.sleep(0.3)
            assert r.status == "stopped" and r.steps[-1].result == "STOPPED by the operator", r
            assert fake.follow.state == "stopped" and fake.follow_cmds[-1]["cmd"] == "stop"
            print(f"  ✅ 說「停」→ 這句話結束（{r.message}），車上收到 stop")

            # 5. Ctrl-C（整句話被取消）也一定送 stop
            fake.people = {3: (fake.x + 2, fake.y)}
            be.new_mission()
            ag = RobotAgent(sk, Script(A("follow_person", person_id=3)), {"log_dir": "runs/test_agent"}, log=log)
            turn = asyncio.create_task(ag.handle("跟著 3 號"))
            while not fake.follow.active:
                await asyncio.sleep(0.05)
            turn.cancel()
            await asyncio.gather(turn, return_exceptions=True)
            await asyncio.sleep(0.3)
            assert fake.follow.state == "stopped" and fake.follow_cmds[-1]["cmd"] == "stop"
            print("  ✅ Ctrl-C → 車上收到 stop")

            # 6. 跟隨中定位壞掉 → Mac 送 stop、回報錯誤（車上也會自己停）
            be.new_mission()
            follow = asyncio.create_task(sk.follow_person(3))
            while not fake.follow.active:
                await asyncio.sleep(0.05)
            fake.health = {"reason": "jump", "tilt": 0.4, "localized": "True"}
            await expect_error(asyncio.wait_for(follow, 5), "ocalization")
            await asyncio.sleep(0.3)
            assert not fake.follow.active
            fake.health = {"reason": "ok", "tilt": 0.4, "localized": "True"}
            await asyncio.sleep(1.2)
            print(f"  ✅ 定位壞掉 → 停止跟隨（車上狀態 {fake.follow.state}）")

            # 7. 車上節點沒回應 → 送 stop、回報錯誤
            be.new_mission()
            fake.follower_alive = False
            await expect_error(sk.follow_person(3), "did not answer")
            await asyncio.sleep(0.3)
            assert fake.follow_cmds[-1]["cmd"] == "stop"
            fake.follower_alive = True
            print("  ✅ 車上節點沒回應 → 3 s 後送 stop、回報錯誤")

            # 8. 沒有 person_follower 節點 → 不送指令
            be.new_mission()
            n = len(fake.follow_cmds)
            fake.nodes.remove("/person_follower")
            await expect_error(sk.follow_person(3), "not running")
            assert len(fake.follow_cmds) == n
            fake.nodes.append("/person_follower")
            print("  ✅ 車上沒開 person_follower → 不送指令，請人啟動")
        print("全部通過")
    finally:
        task.cancel()
        server.close()


asyncio.run(main())

"""建圖 agent 的測試：假 Perceptor（fake_rosbridge）+ 假 MIC（robot/mapping/fake_car 的 docker/ros2/timeout，
跑真的 bagctl.py），模型換成照劇本回答的假決策者。不用真的 LLM、不用真車。

執行：uv run python -m robot.test.test_mapping_agent
"""
import asyncio
import json
import math
import shutil
from pathlib import Path

from robot.fake_rosbridge import FakePerceptor, serve
from robot.mapping.bag import BagRecorder, DryBagCtl
from robot.mapping.fakecar import FakeCar
from robot.mapping.loop_planner import plan_loops
from robot.mapping_agent import FAKE_ROOM, MappingAction, load_cfg, run_mapping
from robot.ros2_backend import Ros2Backend

PORT = 9196
URL = f"ws://127.0.0.1:{PORT}"
ROOT = Path("runs/test_mapping")
TOPICS = ["/zed_48131268/zed_node/left/gray/rect/image", "/tf_static"]
START = (0.0, -1.0, 0.0)
TABLE = (1.5, 0.0, 3.5, 1.0)


class Script:
    """照劇本回答；可以在某一輪丟例外（模擬模型掛掉）。記下每一輪看到的狀況。"""

    def __init__(self, *actions, fail_at=None):
        self.actions = list(actions)
        self.seen = []
        self.fail_at = fail_at

    async def decide(self, obs, images):
        self.seen.append(obs)
        assert images and all(Path(p).exists() for p in images), images
        if self.fail_at is not None and len(self.seen) == self.fail_at:
            raise RuntimeError("model endpoint down")
        return self.actions.pop(0) if self.actions else MappingAction(skill="ask_human", reason="script done")


def A(skill, **kw):
    return MappingAction(skill=skill, reason=kw.pop("reason", "test"), **kw)


def winds_around(points, xy) -> bool:
    """路線有沒有繞住某一點（例如桌子中心）：轉角加總約 ±360°。"""
    tot = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        a1, a2 = math.atan2(y1 - xy[1], x1 - xy[0]), math.atan2(y2 - xy[1], x2 - xy[0])
        tot += math.atan2(math.sin(a2 - a1), math.cos(a2 - a1))
    return abs(abs(math.degrees(tot)) - 360) < 1


def goals(fake):
    return [(m["pose"]["position"]["x"], m["pose"]["position"]["y"]) for t, m in fake.received if t == "/goal_pose"]


def test_planner():
    f = FakePerceptor()
    f.obstacles = list(FAKE_ROOM) + [(6.0, 0.5, 6.2, 1.5)]          # 門關著
    pose = {"x": START[0], "y": START[1], "yaw": 0.0}
    for label in ("door closed", "door open"):
        cands, info = plan_loops(f.costmap_msg(), pose, {})
        assert cands, info.get("reason")
        for c in cands:
            assert winds_around(c.points, (2.5, 0.5)), (label, c.points)
            # 每個點離障礙物至少 inscribed(0.3) + clearance - 一格
            assert not any(f.blocked(x, y, 0.3 + c.clearance_m - 0.11) for x, y in c.points), (label, c.points)
            assert all(-1 < x < 6 and -2 < y < 3 for x, y in c.points), f"{label}: loop leaves the room {c.points}"
            assert c.points[0] == min(c.points, key=lambda p: math.dist(p, START[:2]))
            r = c.route("ccw", 1)
            assert r[-2][:2] == r[0][:2] and r[-1][:2] == r[1][:2], "returns to the start and overlaps one point"
            assert c.enclosed, label
        f.obstacles.pop()
    print("  ✅ 路線：繞桌子一圈、離牆夠遠、不出房間（門開著也一樣）、從最近的點開始、繞回起點多走一點")
    f.obstacles = [(-1.2, -2.2, 1.2, -2.0), (-1.2, 0.0, 1.2, 0.2), (-1.2, -2.0, -1.0, 0.0), (1.0, -2.0, 1.2, 0.0)]
    cands, info = plan_loops(f.costmap_msg(), pose, {})
    assert not cands and "area" in info.get("reason", ""), info.get("reason")
    print(f"  ✅ 太小的空間（2 x 2 m）→ 不給路線：{info['reason']}")


async def test_bagctl():
    root = ROOT / "bagctl"
    shutil.rmtree(root, ignore_errors=True)
    car = FakeCar(root, TOPICS)
    cfg = {"topics": TOPICS, "max_s": 60, "max_gb": 0.5, "reserve_gb": 0.0, "heartbeat_s": 0.5,
           "heartbeat_timeout_s": 3, "min_rate_mb_s": 1, "min_gb_left": 0.001}
    rec = BagRecorder(car.ctl(), cfg, log=lambda *a: None)

    st = await rec.start("b1")
    assert st["state"] == "recording", st
    assert await rec.wait_healthy(5) is None, rec.last
    st = await rec.stop("test")
    assert st["state"] == "stopped" and st["metadata_ok"] and st["exit_code"] == 0 and st["stop_reason"] == "test", st
    print("  ✅ bagctl：開始 → 速率正常 → SIGINT 停止，mcap 正常收尾（metadata.yaml）")

    r = await car.ctl().call("start", "b2", *TOPICS, "--max-s", "60", "--max-gb", "1", "--reserve-gb", "1e9")
    assert not r["ok"] and "disk space" in r["error"], r
    r = await car.ctl().call("start", "b3", *TOPICS, "/not/published", "--max-s", "60", "--max-gb", "1",
                             "--reserve-gb", "0")
    assert not r["ok"] and "/not/published" in r["error"], r
    r = await car.ctl().call("start", "b1", *TOPICS, "--max-s", "60", "--max-gb", "1", "--reserve-gb", "0")
    assert not r["ok"] and "already exists" in r["error"], r
    r = await car.ctl().call("start", "bad;name", *TOPICS, "--max-s", "60", "--max-gb", "1", "--reserve-gb", "0")
    assert not r["ok"], r
    print("  ✅ bagctl 拒絕開始：空間不夠、topic 沒在發、名稱重複、名稱不合法")

    await rec.start("b4")
    r = await car.ctl().call("start", "b5", *TOPICS, "--max-s", "60", "--max-gb", "1", "--reserve-gb", "0")
    assert not r["ok"] and "another recording" in r["error"], r
    await rec.stop()
    print("  ✅ 已經在錄時不能再開一個")

    # 慢機大小上限：假車 1.5 MB/s，上限 0.006 GB → 約 4 s 後 watchdog 自己停
    car.set_rate(1.5e6)
    r = await car.ctl().call("start", "b6", *TOPICS, "--max-s", "60", "--max-gb", "0.006", "--reserve-gb", "0",
                             "--hb-timeout-s", "60")
    assert r["ok"], r
    for _ in range(40):
        await asyncio.sleep(0.5)
        st = (await car.ctl().call("status"))["status"]
        if st["state"] == "stopped":
            break
    assert st["state"] == "stopped" and "size cap" in st["stop_reason"] and st["metadata_ok"], st
    print(f"  ✅ 車上 watchdog：到大小上限自己停（{st['stop_reason']}）")
    car.set_rate(2e6)

    # 心跳：Mac 當掉（不再送心跳）→ 3 s 後自己停
    r = await car.ctl().call("start", "b7", *TOPICS, "--max-s", "60", "--max-gb", "1", "--reserve-gb", "0",
                             "--hb-timeout-s", "3")
    assert r["ok"], r
    for _ in range(40):
        await asyncio.sleep(0.5)
        st = (await car.ctl().call("status"))["status"]
        if st["state"] == "stopped":
            break
    assert st["state"] == "stopped" and "heartbeat" in st["stop_reason"], st
    print(f"  ✅ 車上 watchdog：agent 沒有心跳就自己停（{st['stop_reason']}）")

    # 時間上限：timeout 送 SIGINT
    r = await car.ctl().call("start", "b8", *TOPICS, "--max-s", "2", "--max-gb", "1", "--reserve-gb", "0")
    assert r["ok"], r
    await asyncio.sleep(4)
    st = (await car.ctl().call("status"))["status"]
    assert st["state"] == "stopped" and st["exit_code"] == 124 and st["metadata_ok"], st
    print("  ✅ 時間上限：timeout 送 SIGINT，正常收尾（exit 124）")

    car.env["FAKE_RECORD_FAIL"] = "1"
    r = await car.ctl().call("start", "b9", *TOPICS, "--max-s", "60", "--max-gb", "1", "--reserve-gb", "0")
    car.env.pop("FAKE_RECORD_FAIL")
    assert not r["ok"] and r["status"]["state"] == "stopped", r
    print("  ✅ ros2 bag record 一開始就失敗 → start 回報失敗，附 log")


async def main():
    test_planner()
    await test_bagctl()

    fake, server, task = await serve(PORT, drive_speed=8.0)
    fake.obstacles = list(FAKE_ROOM)
    fake.map_to_odom = (0.0, 0.0, 0.0)
    log = lambda *a: None
    try:
        async with Ros2Backend(url=URL) as be:
            await asyncio.sleep(0.5)
            await be.start_cuvslam()
            await be.start_nvblox()

            def setup(name, rate_bps=2e6, **agent_kw):
                fake.x, fake.y, fake.yaw = START
                fake.unreachable = []
                fake.received.clear()
                be._failures.clear()
                be.new_mission()
                cfg = load_cfg()
                cfg["bag"].update(topics=TOPICS, reserve_gb=0.0, max_gb=0.5, heartbeat_s=0.5, heartbeat_timeout_s=10,
                                  min_rate_mb_s=0.5, expected_rate_mb_s=2.0, min_gb_left=0.001, rate_warmup_s=1.5,
                                  start_healthy_wait_s=8)
                cfg["agent"].update(log_dir=str(ROOT / "log"), image_dir=str(ROOT / "images"), **agent_kw)
                be.cfg["max_goals_per_mission"] = cfg["agent"]["max_goals"]
                d = ROOT / name
                shutil.rmtree(d, ignore_errors=True)
                car = FakeCar(d, TOPICS, rate_bps=rate_bps)
                return cfg, car, BagRecorder(car.ctl(), cfg["bag"], log=log)

            async def bag_state(car):
                return (await car.ctl().call("status"))["status"]

            # 1. 正常：問模型一次 → 繞一圈 → 自動停止錄製
            cfg, car, rec = setup("happy")
            await asyncio.sleep(1.0)
            d = Script(A("run_loop", candidate="A", finish_after=True))
            r = await run_mapping(be, rec, cfg, d, "繞會議室一圈", log=log)
            st = await bag_state(car)
            g = goals(fake)
            assert r.ok and r.decisions == 1 and len(d.seen) == 1, r
            assert st["state"] == "stopped" and st["metadata_ok"] and r.bag["name"] == st["name"], st
            assert len(g) >= 10 and winds_around(g[:-2], (2.5, 0.5)), g
            obs = d.seen[0]
            assert obs.loop_candidates and obs.loop_candidates[0]["est_gb"] >= 0 and obs.recording["state"] == "idle"
            rec_line = json.loads(sorted((ROOT / "log").glob("*.jsonl"))[-1].read_text().splitlines()[-1])
            kinds = [e["event"] for e in rec_line["events"]]
            assert kinds.index("bag_start") < kinds.index("waypoint") and kinds[-1] == "bag_stop", kinds
            print(f"  ✅ 正常：模型只問 1 次 → 錄 bag → 繞桌子一圈 {len(g)} 個點 → 自動停止錄製，紀錄先錄再動")

            # 2. dry-run：問模型、算路線，但不錄、不動
            cfg, car, _ = setup("dry")
            rec = BagRecorder(DryBagCtl(), cfg["bag"], log=log)
            d = Script(A("run_loop", candidate="A", finish_after=True))
            r = await run_mapping(be, rec, cfg, d, "繞會議室一圈", log=log, dry_run=True)
            assert r.ok and not goals(fake) and not rec.active and "would" in r.steps[0].outcome, r
            assert not list(car.rec.iterdir())
            print("  ✅ dry-run：給出完整路線，但沒送任何導航目標、沒開始錄製")

            # 3. 不合格的決定：被擋下、不會動；連續兩次就交給人
            cfg, car, rec = setup("invalid")
            d = Script(A("run_loop", candidate="Z"), A("move", move_kind="drive", amount=0.3))
            r = await run_mapping(be, rec, cfg, d, "繞會議室一圈", log=log)
            assert not r.ok and "invalid" in r.reason and not goals(fake) and not fake.shifts, r
            assert "unknown candidate" in r.steps[0].outcome and "not recording" in r.steps[1].outcome, r.steps
            assert (await bag_state(car))["state"] == "idle"
            print("  ✅ 擋下不存在的路線、還沒錄就移動；連續不合格 → 交給人，車子沒動")

            # 4. 預算：路線比剩下的行駛預算長 → 擋下
            cfg, car, rec = setup("budget", max_total_drive_m=5.0)
            d = Script(A("run_loop", candidate="A"), A("ask_human"))
            r = await run_mapping(be, rec, cfg, d, "繞會議室一圈", log=log)
            assert "drive budget" in r.steps[0].outcome and not goals(fake), r.steps
            print(f"  ✅ 預算：{r.steps[0].outcome}")

            # 5. 一個 waypoint 到不了 → 跳過繼續；回到起點 → 完成
            cfg, car, rec = setup("skip")
            await asyncio.sleep(0.5)
            p = load_route(be, cfg)
            x, y = p[3][:2]
            fake.unreachable = [(x - 0.05, y - 0.05, x + 0.05, y + 0.05)]
            be.cfg["nav_abort_after_plan_failures"] = 2
            d = Script(A("run_loop", candidate="A", finish_after=True))
            r = await run_mapping(be, rec, cfg, d, "繞會議室一圈", log=log)
            assert r.ok and "skipped [3]" in r.steps[0].outcome, r.steps[0].outcome
            assert (await bag_state(car))["state"] == "stopped"
            print("  ✅ 一個點到不了（Nav2 規劃不出路）→ 跳過、繼續繞，回到起點算完成")

            # 6. 連續兩個點到不了 → 交回模型；模型找人 → 錄製停止
            cfg, car, rec = setup("blocked")
            await asyncio.sleep(0.5)
            p = load_route(be, cfg)
            fake.unreachable = [(x - 0.05, y - 0.05, x + 0.05, y + 0.05) for x, y, _ in p[2:4]]
            d = Script(A("run_loop", candidate="A", finish_after=True), A("ask_human", reason="hallway blocked"))
            r = await run_mapping(be, rec, cfg, d, "繞會議室一圈", log=log)
            assert not r.ok and r.decisions == 2 and "interrupted at waypoint 3" in d.seen[1].situation, d.seen[1].situation
            assert (await bag_state(car))["state"] == "stopped"
            print("  ✅ 連續兩個點到不了 → 停下來把狀況交回模型 → 模型找人 → 錄製停止")

            # 7. 錄到一半相機停了（bag 不再變大）→ 不再往下開
            cfg, car, rec = setup("stall")
            fake.speed = 0.6
            async def stall_after_two():
                while len(goals(fake)) < 2:
                    await asyncio.sleep(0.05)
                car.set_rate(0)
            stall = asyncio.create_task(stall_after_two())
            d = Script(A("run_loop", candidate="A", finish_after=True), A("finish", reason="camera stopped"))
            r = await run_mapping(be, rec, cfg, d, "繞會議室一圈", log=log)
            stall.cancel()
            fake.speed = 8.0
            n = len(goals(fake))
            assert "recording unhealthy" in r.steps[0].outcome and n < 8, (r.steps[0].outcome, n)
            assert (await bag_state(car))["state"] == "stopped"
            print(f"  ✅ 錄製中 bag 不再變大（掉幀）→ 第 {n} 個點後就不再送導航目標")

            # 8. 模型在錄製中掛掉 → 不自己亂動，停止錄製、交給人
            cfg, car, rec = setup("model_down")
            d = Script(A("run_loop", candidate="A", finish_after=False), fail_at=2)
            r = await run_mapping(be, rec, cfg, d, "繞會議室一圈", log=log)
            st = await bag_state(car)
            assert not r.ok and "model unavailable" in r.reason and st["state"] == "stopped", (r.reason, st)
            print("  ✅ 模型在錄製中掛掉 → 停止錄製（有確認）、交給人")

            # 9. Ctrl-C：走到一半中斷 → 取消導航目標、停止錄製
            cfg, car, rec = setup("ctrl_c")
            fake.speed = 0.6
            d = Script(A("run_loop", candidate="A", finish_after=True))
            t = asyncio.create_task(run_mapping(be, rec, cfg, d, "繞會議室一圈", log=log))
            while len(goals(fake)) < 3:
                await asyncio.sleep(0.05)
            t.cancel()
            try:
                await t
            except asyncio.CancelledError:
                pass
            fake.speed = 8.0
            await asyncio.sleep(0.3)
            st = await bag_state(car)
            assert st["state"] == "stopped" and st["metadata_ok"], st
            assert not any(s == 2 for s in fake.goals.values()), fake.goals
            print("  ✅ Ctrl-C 走到一半 → 導航目標取消、錄製停止且正常收尾")

            # 10. 模型逾時（想太久）→ 交給人
            cfg, car, rec = setup("slow", decide_timeout_s=0.5)
            class Slow:
                async def decide(self, obs, images):
                    await asyncio.sleep(5)
            r = await run_mapping(be, rec, cfg, Slow(), "繞會議室一圈", log=log)
            assert not r.ok and "model unavailable" in r.reason and not goals(fake), r.reason
            print("  ✅ 模型想太久（逾時）→ 不動、交給人")
        print("全部通過")
    finally:
        task.cancel()
        server.close()


def load_route(be, cfg):
    """拿跟 agent 同一份 costmap 算出來的路線（候選 A、ccw）。"""
    cands, _ = plan_loops(_FAKE_COSTMAP(), be._pose(), cfg["planner"])
    return cands[0].route("ccw", cfg["planner"].get("overlap_waypoints", 1))


def _FAKE_COSTMAP():
    f = FakePerceptor()
    f.obstacles = list(FAKE_ROOM)
    return f.costmap_msg()


asyncio.run(main())

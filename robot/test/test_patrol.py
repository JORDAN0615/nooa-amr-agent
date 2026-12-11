"""巡檢：固定路線、每站轉四面各拍一張（描述在背景）、失敗跳過、E-STOP／定位壞掉中止、「停」（2026-12-03）。

不連車：開車和轉向換成只改假位置的函式；VLM 換成照劇本回答的 describer。
執行：uv run python -m robot.test.test_patrol
"""
import asyncio
import shutil
from pathlib import Path

from PIL import Image as PImage

from robot.agent import RobotSkills
from robot.backend import RobotError
from robot.memory import SceneReport
from robot.skills.base import Turn

OUT = Path("runs/test_patrol")
PLACES = {"home": {"x": -0.5, "y": 2.0, "yaw": -90}, "meeting_204": {"x": 6.15, "y": 0.29, "yaw": 0},
          "room_205": {"x": 8.07, "y": -3.03, "yaw": -90}, "seating": {"x": 0.1, "y": -2.67, "yaw": -130}}


class FakeBe:
    n = 0

    def __init__(self):
        FakeBe.n += 1                                   # 每個情境各自一個記憶庫
        self.cfg = {"agent_image_dir": str(OUT / "img"),
                    "memory": {"dir": str(OUT / f"mem{FakeBe.n}"), "describe_concurrency": 2},
                    "patrols": {"inspection": {"stops": ["meeting_204", "room_205", "seating"], "views": 4,
                                               "return": "home", "settle_s": 0}}}
        self.places = PLACES
        self.pose = {"x": -0.5, "y": 2.0, "yaw_deg": -90.0}
        self.estopped = False
        self.loc_ok = True
        self.cuvslam = True
        self.missions = 0

    def new_mission(self):
        self.missions += 1

    shots: list = []
    MOUNTS = {"front": [0.249, 0.06, 0.046], "left": [-0.06, 0.199, 0.046, 0, 90],
              "right": [0.06, -0.199, 0.046, 0, -90]}

    async def snapshot(self, path, camera=None):
        self.shots.append(camera)
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        PImage.new("RGB", (640, 400), (100, 100, 100)).save(path)
        return path

    def camera_names(self):
        return list(self.MOUNTS)

    def camera_profile(self, which=None):
        return {"color_mount": self.MOUNTS[which or "front"]}

    def localization(self):
        near = next((n for n, p in PLACES.items() if abs(p["x"] - self.pose["x"]) + abs(p["y"] - self.pose["y"]) < 0.1),
                    None)
        return {"tracking": True, **self.pose, "place": near}

    def localization_health(self):
        return {"ok": self.loc_ok, "why": "" if self.loc_ok else "cuVSLAM lost tracking"}


def setup(fail=None, on_arrive=None, dry_run=False, route=None):
    be = FakeBe()
    be.shots = []
    if route:
        be.cfg["patrols"]["inspection"].update(route)
    sk = RobotSkills(be, llm=None, locator=object(), log=lambda *a: None, dry_run=dry_run)
    visits, conc = [], {"now": 0, "max": 0}

    async def go(place):
        visits.append(place)
        await asyncio.sleep(0.01)
        if fail and place in fail:
            fail[place](be)
            raise RobotError(f"Nav2 could not reach {place}: no valid path")
        p = PLACES[place]
        be.pose = {"x": p["x"], "y": p["y"], "yaw_deg": float(p["yaw"])}
        if on_arrive:
            on_arrive(place, be)
        return f"arrived at {place}"

    async def turn(angle_deg):
        y = be.pose["yaw_deg"] + angle_deg
        be.pose["yaw_deg"] = (y + 180) % 360 - 180
        return "turned"

    async def describer(image, place, heading, before):
        conc.setdefault("headings", []).append(heading)
        conc["now"] += 1
        conc["max"] = max(conc["max"], conc["now"])
        await asyncio.sleep(0.03)
        conc["now"] -= 1
        return SceneReport(image_ok=True, summary=f"{place} 的畫面", people_count=1 if place == "seating" else 0,
                           notable=[], anomalies=["走道上有紙箱"] if place == "room_205" else [],
                           changes=["多了一個人"] if before else [])

    if not dry_run:
        sk.skills["navigation"].go_to_place = go
        sk.skills["navigation"].turn = turn
    sk.scene_describer = describer
    return be, sk, visits, conc


async def main():
    shutil.rmtree(OUT, ignore_errors=True)

    # 1. 完整一趟：三站 × 四面 = 12 張，描述同時最多 2 張，最後回家
    be, sk, visits, conc = setup()
    out = await sk.patrol(route="inspection")
    store = sk.skills["memory"].store
    obs = store.query(0)
    assert visits == ["meeting_204", "room_205", "seating", "home"], visits
    assert len(obs) == 12 and all(o.ok and o.source == "patrol" and o.run_id == 1 for o in obs), len(obs)
    heads = sorted(round(o.heading_deg) for o in obs if o.place == "meeting_204")
    assert heads == [-180, -90, 0, 90], heads
    assert conc["max"] == 2, conc
    assert be.missions == 4, "每一段各自算導航目標上限"
    assert "(run #1) done" in out and "3/3 stops, 12/12 photos" in out and "ANOMALIES: 走道上有紙箱" in out, out
    assert store.runs(0)[0]["status"] == "done"
    print("  ✅ 完整一趟：三站各轉四面拍 12 張，描述在背景（同時最多 2 張），回家")

    # 2. 再跑一趟：每張都跟上一趟同地點同方向那張比
    out = await sk.patrol(route="inspection")
    obs2 = [o for o in store.query(0) if o.run_id == 2]
    assert len(obs2) == 12 and all(o.prev_id for o in obs2), [o.prev_id for o in obs2]
    assert all(store.get(o.prev_id).run_id == 1 and store.get(o.prev_id).place == o.place for o in obs2)
    assert "changes: 多了一個人" in out, out
    print("  ✅ 第二趟：每張都跟上一趟同地點同方向的照片比較")

    # 3. 205 到不了：記下原因、跳過，座位區照跑，回家
    be, sk, visits, _ = setup(fail={"room_205": lambda be: None})
    out = await sk.patrol()
    assert visits == ["meeting_204", "room_205", "seating", "home"], visits
    assert "partial" in out and "room_205: MISSED — Nav2 could not reach room_205" in out, out
    assert len(sk.skills["memory"].store.query(0)) == 8
    assert "room_205: Nav2" in sk.skills["memory"].store.runs(0)[0]["note"]
    print("  ✅ 某站到不了：跳過並記原因，其他站照跑")

    # 4. 開往 205 時按了 E-STOP：整趟中止，不回家
    def estop(be):
        be.estopped = True
    be, sk, visits, _ = setup(fail={"room_205": estop})
    out = await sk.patrol()
    assert visits == ["meeting_204", "room_205"], visits
    assert "aborted" in out and "ABORTED: E-STOP is on" in out and "seating: MISSED" in out, out
    assert sk.skills["memory"].store.runs(0)[0]["status"] == "aborted"

    # 5. 在 204 拍完後定位壞了：中止，停在原地
    def lose(place, be):
        if place == "meeting_204":
            be.loc_ok = False
    be, sk, visits, _ = setup(on_arrive=lose)
    out = await sk.patrol()
    assert visits == ["meeting_204"] and "ABORTED: localization is not healthy" in out, (visits, out)
    assert len(sk.skills["memory"].store.query(0)) == 4, "204 的四張照樣存"
    print("  ✅ E-STOP、定位壞掉：整趟中止、不硬開回家，已拍的照樣存")

    # 6. 操作員說「停」（這個 tool 被取消）：記成 aborted，已拍的照片照樣在背景描述存起來
    def slow(place, be):
        pass
    be, sk, visits, _ = setup(on_arrive=slow)
    task = asyncio.ensure_future(sk.patrol())
    while len(visits) < 2:
        await asyncio.sleep(0.005)
    task.cancel()
    try:
        await task
        raise AssertionError("should be cancelled")
    except asyncio.CancelledError:
        pass
    await asyncio.sleep(0.3)
    st = sk.skills["memory"].store
    assert st.runs(0)[0]["status"] == "aborted" and "stopped by the operator" in st.runs(0)[0]["note"]
    assert len(st.query(0)) == 4 and all(o.ok for o in st.query(0)), len(st.query(0))
    print("  ✅ 說「停」：中止並記錄，204 已拍的四張在背景描述完存起來")

    # 6b. 走完回到家、在等照片描述的時候說「停」：以前這一趟會一直是 running、描述也被一起取消
    be, sk, visits, _ = setup()
    describe = sk.scene_describer

    async def slow_describe(image, place, heading, before):
        await asyncio.sleep(0.2)
        return await describe(image, place, heading, before)
    sk.scene_describer = slow_describe
    task = asyncio.ensure_future(sk.patrol())
    while "home" not in visits:
        await asyncio.sleep(0.005)
    await asyncio.sleep(0.05)
    task.cancel()
    try:
        await task
        raise AssertionError("should be cancelled")
    except asyncio.CancelledError:
        pass
    st = sk.skills["memory"].store
    assert st.runs(0)[0]["status"] == "aborted" and "stopped by the operator" in st.runs(0)[0]["note"], st.runs(0)
    for _ in range(100):
        if len(st.query(0)) == 12:
            break
        await asyncio.sleep(0.05)
    assert len(st.query(0)) == 12 and all(o.ok for o in st.query(0)), len(st.query(0))
    print("  ✅ 等照片描述時說「停」：這一趟記成 aborted，12 張照樣在背景描述完存起來")

    # 6c. 程式出錯（不是 RobotError）：這一趟記成 aborted 並寫原因，錯誤照樣往上丟
    be, sk, visits, _ = setup()

    async def broken_turn(angle_deg):
        raise ValueError("bad angle")
    sk.skills["navigation"].turn = broken_turn
    try:
        await sk.patrol()
        raise AssertionError("should raise")
    except ValueError:
        pass
    run = sk.skills["memory"].store.runs(0)[0]
    assert run["status"] == "aborted" and run["note"].startswith("failed: ValueError"), run
    print("  ✅ 程式出錯：這一趟記成 aborted、寫下原因（不會一直是 running）")

    # 6d. 三顆相機、不轉向（2026-12-09 咖啡廳路線）：每站 front / left / right 各一張，不呼叫 turn
    tri = {"cameras": ["front", "left", "right"], "views": 1}
    be, sk, visits, conc = setup(route=tri)

    async def no_turn(angle_deg):
        raise AssertionError("views 1 should not turn")
    sk.skills["navigation"].turn = no_turn
    out = await sk.patrol()
    st = sk.skills["memory"].store
    obs = st.query(0)
    assert visits == ["meeting_204", "room_205", "seating", "home"], visits
    assert be.shots == ["front", "left", "right"] * 3, be.shots
    assert len(obs) == 9 and all(o.ok for o in obs), len(obs)
    m = {o.note: round(o.heading_deg) for o in obs if o.place == "meeting_204"}
    assert m == {"front camera": 0, "left camera": 90, "right camera": -90}, m
    assert len({o.photo for o in obs}) == 9, "三顆的照片檔名不能重複"
    assert any("left camera" in h for h in conc["headings"]) and any("right camera" in h for h in conc["headings"])
    assert "3/3 stops, 9/9 photos" in out, out
    out = await sk.patrol()
    for o in (o for o in st.query(0) if o.run_id == 2):
        prev = st.get(o.prev_id)
        assert prev and prev.run_id == 1 and prev.note == o.note and prev.place == o.place, (o.note, prev)
    print("  ✅ 三顆相機不轉向：每站 front/left/right 各拍一張、各自描述，下一趟跟同一顆相機的上一張比")

    # 6e. 路線寫了車上沒有的相機：擋下
    be, sk, _, _ = setup(route={"cameras": ["front", "back"], "views": 1})
    assert "cameras the robot does not have: ['back']" in sk.check("patrol", {}, Turn())
    print("  ✅ 路線寫了不存在的相機會擋")

    # 7. dry-run：只檢查，不拍、不存；8. 路線名稱檢查
    be, sk, visits, _ = setup(dry_run=True)

    async def dry_go(place):
        return f"[dry-run] would drive to {place}"
    sk.skills["navigation"].go_to_place = dry_go
    out = await sk.patrol()
    assert out.startswith("[dry-run] patrol inspection") and "would drive to home" in out, out
    assert sk.skills["memory"].store.query(0) == []
    assert "unknown patrol route 'night'" in sk.check("patrol", {"route": "night"}, Turn())
    assert sk.check("patrol", {}, Turn()) is None
    print("  ✅ dry-run 只檢查不拍；不存在的路線會擋")

    # 8. 回 home 遇到 ABORTED 且定位正常 → 冷靜等待後重試一次並成功回家；若 E-STOP 則立刻中止不重試
    be, sk, visits, _ = setup()
    be.cfg["nav_aborted_retry_wait_s"] = 0.02
    home_tries = [0]
    orig_go = sk.skills["navigation"].go_to_place

    async def flaky_home(place):
        if place == "home":
            home_tries[0] += 1
            if home_tries[0] == 1:
                visits.append(place)
                raise RobotError("Navigation to home ended with ABORTED. The path may be blocked.")
        return await orig_go(place)

    sk.skills["navigation"].go_to_place = flaky_home
    out = await sk.patrol()
    assert home_tries[0] == 2 and "return to home failed" not in out and "(run #1) done" in out, (home_tries, out)
    print("  ✅ 巡檢回 home 遇 ABORTED（定位正常）→ 等待後重試成功回家")

    # 巡檢發現新東西：每張照片拍一組深度、描述完在背景找；巡檢不等它、摘要說有幾張在找
    be, sk, visits, _ = setup()
    objs = sk.skills["objects"]
    depth_calls, found = [], []
    release = asyncio.Event()                        # 審核卡住直到巡檢結束（不靠計時，慢機器也一樣）

    async def capture_depth(camera):
        depth_calls.append(camera)
        return Path(f"/tmp/fake_{len(depth_calls)}_rgbd.json")

    async def discover(described, meta):
        obs = await described
        await release.wait()
        found.append((obs.place, meta.name))
        return {"found": [], "rejected": [], "skipped": []}
    objs.capture_depth, objs.discover = capture_depth, discover
    out = await sk.patrol()
    assert len(depth_calls) == 12 and not found, (len(depth_calls), found)
    assert "looking for new things in 12 photos in the background" in out, out
    from robot.skills.patrol import BACKGROUND
    assert len(BACKGROUND) == 12, len(BACKGROUND)    # 巡檢回來時 12 個找新東西的工作都還在背景
    release.set()
    await asyncio.wait_for(asyncio.gather(*list(BACKGROUND)), 5)
    assert len(found) == 12 and ("meeting_204", "fake_1_rgbd.json") in found, found
    print("  ✅ 巡檢每張照片拍深度、在背景找新東西，不拖巡檢")

    # 9. 防 cuVSLAM 掉幀回歸測試：行進／回 home 期間不可呼叫 DINO（recheck / discover），停妥後才執行
    be, sk, visits, _ = setup()
    objs = sk.skills["objects"]
    driving_active = [True]
    dino_while_driving = []
    recheck_calls, discover_started = [], []
    orig_go_9 = sk.skills["navigation"].go_to_place

    async def tracked_go(place):
        r = await orig_go_9(place)
        if place == "home":
            driving_active[0] = False
        return r

    async def capture_depth_9(camera):
        return Path(f"/tmp/deferred_{len(visits)}_{camera}_rgbd.json")

    async def recheck_9(cap):
        if driving_active[0]:
            dino_while_driving.append(("recheck", list(visits)))
        recheck_calls.append(cap["common"]["place"])
        return {"seen": [1] if len(recheck_calls) == 1 else [], "missed": [], "missing": []}

    async def discover_9(described, meta):
        if driving_active[0]:
            dino_while_driving.append(("discover", list(visits)))
        obs = await described
        discover_started.append((obs.place, meta.name))
        return {"found": [], "rejected": [], "skipped": []}

    sk.skills["navigation"].go_to_place = tracked_go
    objs.capture_depth = capture_depth_9
    objs.recheck = recheck_9
    objs.discover = discover_9
    out = await sk.patrol()
    assert not dino_while_driving, f"DINO ran while driving: {dino_while_driving}"
    assert len(recheck_calls) == 12 and "known objects rechecked: seen again [1]" in out, (len(recheck_calls), out)
    await asyncio.wait_for(asyncio.gather(*list(BACKGROUND)), 5)
    assert len(discover_started) == 12 and not dino_while_driving, (len(discover_started), dino_while_driving)
    print("  ✅ 防掉幀回歸：行進與回程期間 0 次 DINO，回 home 停妥後才執行 recheck 與 discover")

    # 9b. 行進途中被取消：未啟動的 discover 深度檔應被清理，且不執行 recheck
    be, sk, visits, _ = setup()
    objs = sk.skills["objects"]
    cleaned, recheck_after_cancel = [], []
    orig_go_9b = sk.skills["navigation"].go_to_place

    async def cancel_on_second(place):
        if place == "room_205":
            raise asyncio.CancelledError()
        return await orig_go_9b(place)

    async def capture_depth_9b(camera):
        return Path(f"/tmp/cancel_depth_{len(visits)}_{camera}_rgbd.json")

    async def recheck_9b(cap):
        recheck_after_cancel.append(cap)
        return {"seen": [], "missed": [], "missing": []}

    sk.skills["navigation"].go_to_place = cancel_on_second
    objs.capture_depth = capture_depth_9b
    objs.recheck = recheck_9b
    objs._cleanup = lambda meta, keep_color: cleaned.append((meta.name, keep_color))
    try:
        await sk.patrol()
        raise AssertionError("should have been cancelled")
    except asyncio.CancelledError:
        pass
    assert not recheck_after_cancel, recheck_after_cancel
    assert len(cleaned) == 4 and all(not keep for _, keep in cleaned), cleaned
    if BACKGROUND:
        await asyncio.wait_for(asyncio.gather(*list(BACKGROUND), return_exceptions=True), 5)
    print("  ✅ 巡檢途中取消：不跑 recheck，且已拍未送出的深度檔全數清理")
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

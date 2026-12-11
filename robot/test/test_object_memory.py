"""物件記憶（2026-12-11）：審核過的東西都記、fixed / movable 兩類的信任規則、先問再開過去、到了沒看到就標 missing、
巡檢順便用偵測器確認（只比方向）。

不連車：找東西換成照劇本回答的假函式，開車只記下目標，偵測服務換成照劇本回答的框。
執行：uv run python -m robot.test.test_object_memory
"""
import asyncio
import math
import shutil
import sqlite3
import time
from pathlib import Path

from robot.agent import PastTurn, RobotSkills
from robot.backend import RobotError
from robot.geometry import Pose2D
from robot.memory import MemoryStore, SceneReport, object_trust
from robot.object_nav import NotFound, ObjectFix
from robot.skills import objects as objects_mod
from robot.skills.base import Turn
from robot.skills.patrol import _object_line

OUT = Path("runs/test_object_memory")
PLACES = {"home": {"x": 0.0, "y": 0.0, "yaw": 0}, "back_corner": {"x": 22.0, "y": 1.0, "yaw": 60}}


class FakeBe:
    n = 0

    def __init__(self):
        FakeBe.n += 1
        self.cfg = {"memory": {"dir": str(OUT / f"mem{FakeBe.n}")}, "agent_image_dir": str(OUT / "img"),
                    "nav_aborted_retries": 0}
        self.places = PLACES
        self.goals: list = []
        self.fail_goals: set = set()
        self.estopped = False

    async def navigate_pose(self, x, y, yaw_deg):
        self.goals.append((round(x, 2), round(y, 2), round(yaw_deg)))
        if (round(x, 2), round(y, 2)) in self.fail_goals:
            raise RobotError(f"Nav2 goal ({x:.2f}, {y:.2f}) ended with ABORTED")

    def localization(self):
        return {"tracking": True, "x": 0.0, "y": 0.0, "yaw_deg": 0.0, "place": "home"}

    def localization_health(self):
        return {"ok": True, "why": ""}

    def new_mission(self):
        pass


def fix(target="red fire extinguisher", at=(22.35, 1.69), verified=True, stays_put=True, camera="left"):
    return ObjectFix(target, (0, 0, 10, 10), 1.1, (1.0, 0.5, 0.14), at, Pose2D(22.13, 1.14, math.radians(68.6)),
                     Pose2D(21.37, 0.36, math.radians(-74.1)), Path("runs/object_images/x.jpg"), "script",
                     camera=camera, score=0.72, verified=verified, stays_put=stays_put)


class FakeLocator:
    """偵測服務：照劇本回框（boxes 的中心 x 決定方向）。"""

    def __init__(self):
        self.boxes: list = []
        self.calls: list = []

    async def detect(self, image_path, noun, threshold, timeout):
        self.calls.append(noun)
        return {"width": 1920, "height": 1200, "boxes": self.boxes}


def box_at(bearing_deg, label="fire extinguisher"):
    fx = 960 / math.tan(math.radians(52))
    u = 960 - fx * math.tan(math.radians(bearing_deg))
    return {"box": [u - 30, 500, u + 30, 650], "score": 0.8, "label": label}


def setup():
    be = FakeBe()
    loc = FakeLocator()
    sk = RobotSkills(be, llm=None, locator=loc, log=lambda *a: None)
    return be, sk, loc, sk.skills["objects"]


async def raises(coro, contains):
    try:
        await coro
    except RobotError as e:
        assert contains in str(e), e
        return
    raise AssertionError(f"expected RobotError containing {contains!r}")


async def main():
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)

    # 1. 舊資料庫（2026-12-10 的 objects 表）打開時補上新欄位，舊的那列讀得到、當 movable
    old = OUT / "legacy"
    old.mkdir()
    db = sqlite3.connect(old / "memory.db")
    db.executescript("""CREATE TABLE objects (id INTEGER PRIMARY KEY, name TEXT NOT NULL, place TEXT NOT NULL DEFAULT '',
        x REAL NOT NULL, y REAL NOT NULL, z REAL, goal_x REAL NOT NULL, goal_y REAL NOT NULL, goal_yaw REAL NOT NULL,
        first_seen REAL NOT NULL, last_seen REAL NOT NULL, seen_count INTEGER NOT NULL DEFAULT 1,
        last_checked REAL NOT NULL, status TEXT NOT NULL DEFAULT 'seen', source TEXT NOT NULL DEFAULT '',
        camera TEXT NOT NULL DEFAULT '', score REAL, verified INTEGER, image TEXT NOT NULL DEFAULT '');
        INSERT INTO objects (name, place, x, y, z, goal_x, goal_y, goal_yaw, first_seen, last_seen, last_checked)
        VALUES ('red fire extinguisher', 'back_corner', 22.35, 1.69, 0.14, 22.13, 1.14, 68.6, 1, 1, 1);""")
    db.commit()
    db.close()
    s = MemoryStore(old, retention_days=1e6)
    o = s.get_object(1)
    assert o.mobility == "movable" and o.misses == 0 and o.seen_x is None, o
    s.close()
    print("  ✅ 舊的 objects 表打開時補上 mobility / seen / misses 欄位，舊資料照樣讀得到")

    # 2. 合併：同一種東西（名稱最後一個字）0.5 m 內算同一個；不同種、或 3.5 m 外的同種是另一個
    s = MemoryStore(OUT / "merge", retention_days=1e6)
    a = s.remember_object(name="Red fire extinguisher", x=22.35, y=1.69, goal=(22.13, 1.14, 68.6), mobility="fixed")
    b = s.remember_object(name="fire extinguisher", x=22.49, y=1.66, goal=(22.23, 1.12, 64.1), seen=(21.4, 0.4, -71))
    assert a == b and s.get_object(a).name == "red fire extinguisher" and s.get_object(a).seen_count == 2
    assert s.get_object(a).mobility == "fixed", "mobility=None 不改原本的"
    assert s.get_object(a).seen_x == 21.4
    c = s.remember_object(name="trash can", x=22.4, y=1.7, goal=(22.1, 1.1, 60))
    t1 = s.remember_object(name="round table", x=9.84, y=-0.30, goal=(9.47, -0.78, 52))
    t2 = s.remember_object(name="long table", x=11.80, y=-3.26, goal=(11.31, -2.92, -35))
    assert len({a, c, t1, t2}) == 4
    print("  ✅ 合併：兩次滅火器（差 0.14 m、說法不同）是同一筆；垃圾桶、兩張相距 3.5 m 的桌子各自一筆")

    # 3. 信任：fixed 一直信；movable 超過 24 h 不信；missing 不信；巡檢連續 2 次沒看到才 missing，看到就歸零
    now = time.time()
    s.db.execute("UPDATE objects SET last_seen = ? WHERE id IN (?, ?)", (now - 30 * 3600, a, t1))
    s.db.commit()
    assert object_trust(s.get_object(a), now) is None, "固定的東西 30 小時前看到照樣信"
    why = object_trust(s.get_object(t1), now)
    assert why and "30 h ago" in why and "24 h" in why, why
    assert object_trust(s.get_object(c), now) is None, "會搬動但一天內看到：信"
    assert s.object_missed(a, limit=2) == "seen" and s.get_object(a).misses == 1
    s.object_seen_again(a)
    assert s.get_object(a).misses == 0
    assert s.object_missed(a, limit=2) == "seen" and s.object_missed(a, limit=2) == "missing"
    assert "marked missing" in object_trust(s.get_object(a), now)
    s.object_seen_again(a)
    assert s.get_object(a).status == "seen", "巡檢又看到：恢復"
    s.close()
    print("  ✅ 信任：fixed 一直信、movable 超過一天不信、連續兩次沒看到才 missing、又看到就恢復")

    # 4. 找到東西：審核通過才記（fixed / movable 照審核員）；沒審過的不記；dry-run 不記
    be, sk, loc, objs = setup()
    found = {"fix": fix()}

    async def fake_find(backend, locator, target, go=True, log=print):
        f = found["fix"]
        if isinstance(f, Exception):
            raise f
        return f
    objects_mod.go_to_object = fake_find
    out = await sk.look_for(object="red fire extinguisher")
    assert "remembered as known object #1" in out, out
    o = objs.store.get_object(1)
    assert (o.mobility, o.place, o.camera, o.verified) == ("fixed", "back_corner", "left", True), o
    assert (round(o.seen_x, 2), round(o.goal_yaw)) == (21.37, 69), o
    found["fix"] = fix("blue chair", at=(5.0, 5.0), verified=None, stays_put=False)
    out = await sk.look_for(object="blue chair")
    assert "remembered" not in out and len(objs.store.objects(include_missing=True)) == 1
    found["fix"] = fix("red chair", at=(3.0, -2.0), stays_put=False)
    out = await sk.go_to_object(object="red chair")
    assert "remembered as known object #2" in out and objs.store.get_object(2).mobility == "movable", out
    print("  ✅ 審核通過才記（滅火器記成 fixed、椅子 movable），沒審過的不記")

    # 5. 給模型看的清單：信任與原因
    objs.store.db.execute("UPDATE objects SET last_seen = ? WHERE id = 2", (time.time() - 26 * 3600,))
    objs.store.db.commit()
    lst = {e["id"]: e for e in objs.known_list()}
    assert lst[1]["trusted"] and lst[1]["near"] == "back_corner" and "why_not" not in lst[1], lst[1]
    assert not lst[2]["trusted"] and "26 h ago" in lst[2]["why_not"], lst[2]
    print("  ✅ known_objects：滅火器 trusted；椅子 26 小時前看到 → 不信並寫出原因")

    # 6. 先問再開：沒 offer 不能開；offer 之後還要上一句是 ask_operator；不信的不能 offer
    await raises(sk.offer_known_object(object_id=2), "not trusted")
    await raises(sk.offer_known_object(object_id=9), "no known object #9")
    turn_asked = Turn(earlier=[PastTurn(request="帶我去找滅火器", outcome="asked: 上次在 back_corner 看到，要過去嗎？",
                                        ended_at=None)])
    why = sk.check("go_to_known_object", {"object_id": 1}, turn_asked)
    assert why and "offer_known_object" in why, why
    out = await sk.offer_known_object(object_id=1)
    assert "back_corner" in out and "object_id=1" in out, out
    why = sk.check("go_to_known_object", {"object_id": 1}, Turn())
    assert why and "ask_operator" in why, why
    assert sk.check("go_to_known_object", {"object_id": 1}, turn_asked) is None
    objs._offers[1] = time.time() - 11 * 60
    assert "offer_known_object" in sk.check("go_to_known_object", {"object_id": 1}, turn_asked), "問太久以前不算"
    print("  ✅ 先問再開：沒 offer、沒問過、問太久以前都擋下；不信的、不存在的不能 offer")

    # 7. 開過去：到了看到 → 確認、更新時間；停車點開不到 → 改去當初看到它的位置
    objs._offers[1] = time.time()
    found["fix"] = fix()
    out = await sk.go_to_known_object(object_id=1)
    assert be.goals[-1] == (22.13, 1.14, 69) and "confirmed 'red fire extinguisher' is here" in out, out
    assert objs.store.get_object(1).seen_count == 2
    assert 1 not in objs._offers, "一次同意只開一趟"
    be.fail_goals = {(22.13, 1.14)}
    objs._offers[1] = time.time()
    out = await sk.go_to_known_object(object_id=1)
    assert be.goals[-2:] == [(22.13, 1.14, 69), (21.37, 0.36, -74)] and "usual stop point failed" in out, out
    be.fail_goals = set()
    print("  ✅ 開過去後確認看到；停車點開不到時改去當初看到它的位置")

    # 8. 到了沒看到：標 missing、車子留在原地，之後不能再 offer
    objs._offers[1] = time.time()
    found["fix"] = NotFound("Cannot find 'red fire extinguisher' in any camera")
    n = len(be.goals)
    out = await sk.go_to_known_object(object_id=1)
    assert "marked missing" in out and "stays here" in out and len(be.goals) == n + 1, out
    assert objs.store.get_object(1).status == "missing"
    await raises(sk.offer_known_object(object_id=1), "marked missing")
    print("  ✅ 到了沒看到：標 missing、不再開去別處，之後也不能再 offer")

    # 9. 巡檢確認：只確認 4 m 內、在畫面裡的；方向對得上才算看到；連續兩次沒看到才 missing
    be, sk, loc, objs = setup()
    st = objs.store
    ext = st.remember_object(name="red fire extinguisher", x=22.42, y=1.67, goal=(22.13, 1.14, 68.6), mobility="fixed")
    far = st.remember_object(name="fire extinguisher", x=5.0, y=-4.0, goal=(5.0, -4.5, 90), mobility="fixed")
    photo = OUT / "p.jpg"
    photo.write_bytes(b"x")
    # back_corner 左相機（實測：車子在 (21.39, 0.42)、相機朝 16°，滅火器預期在 +35°，框在 +24..+33°）
    cap = {"common": {"x": 21.39, "y": 0.42, "heading_deg": 16.0}, "photo": photo, "camera": "left", "error": None}
    loc.boxes = [box_at(28.0)]
    r = await objs.recheck(cap)
    assert r == {"seen": [ext], "missed": [], "missing": []} and loc.calls == ["red fire extinguisher"], (r, loc.calls)
    loc.boxes = [box_at(-40.0)]                       # 有滅火器，但方向不對（另一個）
    r = await objs.recheck(cap)
    assert r["missed"] == [ext] and st.get_object(ext).status == "seen"
    loc.boxes = []
    r = await objs.recheck(cap)
    assert r["missing"] == [ext] and st.get_object(ext).status == "missing"
    loc.boxes = [box_at(30.0)]
    r = await objs.recheck(cap)
    assert r["seen"] == [ext] and st.get_object(ext).status == "seen" and st.get_object(far).last_checked < time.time()
    loc.calls = []
    r = await objs.recheck({**cap, "common": {"x": 21.39, "y": 0.42, "heading_deg": -164.0}})   # 背對它
    assert loc.calls == [] and r == {"seen": [], "missed": [], "missing": []}
    r = await objs.recheck({**cap, "error": "photo failed"})
    assert loc.calls == []
    print("  ✅ 巡檢確認：方向對得上才算看到、方向不對算沒看到、連續兩次才 missing、背對或拍照失敗不確認")

    # 10. 巡檢結果的一句話
    assert _object_line([]) == ""
    line = _object_line([{"seen": [1], "missed": [], "missing": []}, {"seen": [], "missed": [3], "missing": [3]},
                         RuntimeError("x")])
    assert line == "known objects rechecked: seen again [1]; not seen where expected [3]; now marked missing [3]; " \
                   "1 checks failed", line
    print("  ✅ 巡檢摘要寫出看到、沒看到、標 missing 的物件")
    sk.close()

    # 11. VLM 列的東西名稱跟描述一起存（Obs.objects），舊的紀錄讀出來是空的
    s = MemoryStore(OUT / "objs", retention_days=1e6)
    rep_ = SceneReport(image_ok=True, summary="x", people_count=0, notable=[], anomalies=[], changes=[],
                       objects=["red fire extinguisher", "black wheeled cart"])
    oid = s.add(t=time.time(), source="patrol", report=rep_)
    assert s.get(oid).objects == ["red fire extinguisher", "black wheeled cart"]
    old_rep = SceneReport(image_ok=True, summary="x", people_count=0, notable=[], anomalies=[], changes=[])
    assert s.get(s.add(t=time.time(), source="patrol", report=old_rep)).objects == []
    s.close()
    print("  ✅ 描述時列的英文東西名稱跟紀錄一起存")

    # 12. 巡檢發現新東西：通過審核的記下（source patrol）、沒通過的不記、附近已知的同種不重審；深度檔審完刪掉
    be, sk, loc, objs = setup()
    st = objs.store
    known_ext = st.remember_object(name="red fire extinguisher", x=22.42, y=1.67, goal=(22.1, 1.1, 68), mobility="fixed")

    class DiscLocator:
        def __init__(self):
            self.reviewed = []
            self.verdicts = []

        async def candidates(self, cap, target, backend, cfg, log=print, q=None):
            assert q.noun == target and cap["camera"] == "zed_left", (q, cap.get("camera"))
            at = {"black wheeled cart": (20.0, 2.0), "blue trash can": (21.0, 3.0),
                  "fire extinguisher": (22.5, 1.6)}.get(target)
            if at is None:
                return {"query": {}, "kept": [], "rejected": []}
            f = fix(target, at=at, stays_put=None)
            return {"query": {}, "kept": [{"box": [10, 10, 50, 50], "score": 0.6, "label": target, "fix": f}],
                    "rejected": []}

        async def review_many(self, image_path, items, timeout):
            self.reviewed.append([c["label"] for c in items])
            return self.verdicts

    dl = DiscLocator()
    sk.locator = dl

    def depth_set(stem):
        d = OUT / "objimg"
        d.mkdir(exist_ok=True)
        (d / f"{stem}_color.jpg").write_bytes(b"jpg")
        (d / f"{stem}_depth.bin").write_bytes(b"\0" * 16)
        (d / f"{stem}_rgbd.json").write_text(
            '{"color": "%s_color.jpg", "depth": "%s_depth.bin", "typecode": "f", "width": 2, "height": 2, '
            '"scale": 1.0, "color_info": {}, "depth_info": {}, "robot": {"x": 21.4, "y": 0.4, "yaw": 16}, '
            '"camera": "zed_left"}' % (stem, stem))
        return d / f"{stem}_rgbd.json"

    async def described(names, ok=True):
        class O:
            pass
        o = O()
        o.ok, o.objects = ok, names
        return o

    dl.verdicts = [{"ok": True, "seen_as": "black cart with wheels", "stays_put": False},
                   {"ok": False, "seen_as": "a person, not a trash can", "stays_put": False}]
    meta = depth_set("a_left")
    r = await objs.discover(described(["fire extinguisher", "black wheeled cart", "blue trash can", "plant"]), meta)
    assert dl.reviewed == [["black wheeled cart", "blue trash can"]], dl.reviewed     # 滅火器附近已知、plant 沒框、最多 3 個
    assert r["skipped"] == ["fire extinguisher"] and r["rejected"] == [("blue trash can", "a person, not a trash can")]
    (cid, cname), = r["found"]
    o = st.get_object(cid)
    assert (o.name, o.source, o.mobility, o.verified) == ("black wheeled cart", "patrol", "movable", True), o
    assert st.get_object(known_ext).seen_count == 1, "附近已知的不重審、不動"
    assert not meta.exists() and not meta.with_name("a_left_depth.bin").exists()
    assert meta.with_name("a_left_color.jpg").exists(), "有記下東西：留彩色照片當證據"
    dl.verdicts = [{"ok": False, "seen_as": "x", "stays_put": False}]
    meta = depth_set("b_left")
    r = await objs.discover(described(["blue trash can"]), meta)
    assert r["found"] == [] and not meta.with_name("b_left_color.jpg").exists(), "沒記下東西：照片也刪"
    n = len(dl.reviewed)
    meta = depth_set("c_left")
    await objs.discover(described(["black wheeled cart"], ok=False), meta)
    await objs.discover(described([]), depth_set("d_left"))
    await objs.discover(described(["black wheeled cart"]), None)
    assert len(dl.reviewed) == n and not meta.exists(), "描述失敗、沒列東西、沒深度：不審，深度檔照樣刪"
    print("  ✅ 巡檢發現：通過審核才記、附近已知的不重審、最多 3 個、深度檔審完刪掉（記下的留彩色照片）")

    # 13. 給模型的清單：可信的、固定的在前；同一地點同一種只留最新的
    for i in range(5):
        st.remember_object(name="white chair", x=21.0 + i, y=3.0, goal=(21.0 + i, 2.5, 90), place="back_corner",
                           t=time.time() - 3600 * (i + 1))
    old_box = st.remember_object(name="cardboard box", x=5, y=5, goal=(5, 4.5, 90), place="room_205",
                                 t=time.time() - 40 * 3600)
    lst = objs.known_list()
    names = [e["name"] for e in lst]
    assert names.count("white chair") == 1 and lst[0]["mobility"] == "fixed" and lst[-1]["id"] == old_box, names
    print("  ✅ known_objects：固定的在前、不信的在後、同地點同種只留一筆")
    sk.close()
    shutil.rmtree(OUT, ignore_errors=True)
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

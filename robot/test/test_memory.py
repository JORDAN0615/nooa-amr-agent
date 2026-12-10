"""記憶 skill：remember_here 拍照 → VLM 描述 → 存；跟同地點同朝向的上一筆並排比較；recall 撈出來（2026-12-03）。

不連車：假的 backend 給照片和位置；VLM 換成照劇本回答的 describer。
執行：uv run python -m robot.test.test_memory
"""
import asyncio
import shutil
import time
from pathlib import Path

from PIL import Image as PImage

from robot.agent import RobotSkills
from robot.backend import RobotError
from robot.memory import MemoryStore, SceneReport
from robot.skills import CATALOG, MOVING_TOOLS
from robot.skills import memory as memskill

OUT = Path("runs/test_memory")


class FakeBe:
    def __init__(self):
        self.cfg = {"agent_image_dir": str(OUT / "img"),
                    "memory": {"dir": str(OUT / "mem"), "retention_days": 30, "match_heading_deg": 30,
                               "match_dist_m": 1.0}}
        self.pose = {"x": 6.15, "y": 0.29, "yaw_deg": -90.0, "place": "meeting_204"}
        self.color = (90, 90, 90)
        self.fail_snapshot = False
        self.cuvslam = True

    async def snapshot(self, path):
        if self.fail_snapshot:
            raise RobotError("no image within 5 s")
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        PImage.new("RGB", (1920, 1200), self.color).save(path)
        return path

    def localization(self):
        return {"tracking": True, **self.pose}

    def localization_health(self):
        return {"ok": True, "why": ""}


def report(summary, people=0, anomalies=(), changes=(), notable=()):
    return SceneReport(image_ok=True, summary=summary, people_count=people, notable=list(notable),
                       anomalies=list(anomalies), changes=list(changes))


def setup(answers):
    be = FakeBe()
    sk = RobotSkills(be, llm=None, locator=object(), log=lambda *a: None)
    calls = []

    async def describer(image, place, heading, before):
        calls.append({"image": Path(image), "place": place, "heading": heading, "before": before})
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    sk.scene_describer = describer
    return be, sk, calls


async def main():
    shutil.rmtree(OUT, ignore_errors=True)
    assert "remember_here" in CATALOG and "recall" in CATALOG
    assert "remember_here" not in MOVING_TOOLS and "recall" not in MOVING_TOOLS

    answers = [
        report("會議室，長桌和六張椅子，沒有人", changes=["這筆不該有變化"]),             # 1
        report("會議室，兩個人坐在桌邊", people=2, changes=["多了兩個人"]),                # 2
        report("走廊，門關著"),                                                          # 3
        report("座位區旁的空地", anomalies=["走道上有一個大紙箱"]),                         # 4
        report("座位區旁的空地，紙箱還在", anomalies=["走道上有一個大紙箱"], changes=["沒有變化"]),  # 5
        report("遠處另一個點"),                                                          # 6
        asyncio.TimeoutError(),                                                         # 7
    ]
    be, sk, calls = setup(answers)
    store = sk.skills["memory"].store

    # 1. 第一次在 204：沒有上一張 → 單張照片、before 空白；VLM 亂給的 changes 會被清掉
    out = await sk.remember_here(note="開會前")
    assert "record #1" in out and "沒有人" in out and "changes" not in out, out
    assert calls[0]["before"] == "" and calls[0]["image"].name.endswith("_h-90.jpg"), calls[0]
    o1 = store.get(1)
    assert o1.ok and o1.place == "meeting_204" and o1.changes == [] and o1.note == "開會前" and o1.prev_id is None
    assert (store.root / o1.photo).exists() and o1.photo.startswith(time.strftime("%Y-%m-%d"))
    print("  ✅ 第一次記錄：單張照片給 VLM，存了地點、朝向、描述、照片")

    # 2. 同地點、朝向差 10° → 跟 #1 並排比較
    time.sleep(1.05)                               # 照片檔名到秒，避免同一秒覆蓋
    be.pose["yaw_deg"] = -80.0
    be.color = (120, 100, 90)
    out = await sk.remember_here()
    c = calls[1]
    assert c["before"].startswith("BEFORE (") and "沒有人" in c["before"], c["before"]
    assert c["image"].name.endswith("_vs_prev.jpg"), c
    with PImage.open(c["image"]) as im:
        assert im.width == 960 * 2 + 8, im.size
    o2 = store.get(2)
    assert o2.prev_id == 1 and o2.changes == ["多了兩個人"] and o2.people == 2
    assert "changes since" in out and "多了兩個人" in out, out
    print("  ✅ 同地點同朝向：上一張和這一張並排給 VLM，記下變化")

    # 3. 同地點但朝向差 170° → 不算同一個畫面，沒有上一張
    time.sleep(1.05)
    be.pose["yaw_deg"] = 90.0
    await sk.remember_here()
    assert calls[2]["before"] == "" and store.get(3).prev_id is None
    print("  ✅ 朝向不同：不比較")

    # 4～6. 不在有名字的地點：用距離配對（1 m 內才算同一點）
    be.pose = {"x": 1.0, "y": 1.0, "yaw_deg": 0.0, "place": None}
    time.sleep(1.05)
    await sk.remember_here()
    be.pose = {"x": 1.5, "y": 1.0, "yaw_deg": 5.0, "place": None}
    time.sleep(1.05)
    await sk.remember_here()
    assert store.get(5).prev_id == 4 and store.get(5).place == "", store.get(5)
    be.pose = {"x": 5.0, "y": 5.0, "yaw_deg": 0.0, "place": None}
    time.sleep(1.05)
    await sk.remember_here()
    assert store.get(6).prev_id is None
    print("  ✅ 沒名字的地點：0.5 m 內配對、4 m 外不配對")

    # 7. VLM 逾時：照片照存、標失敗，告訴模型
    time.sleep(1.05)
    try:
        await sk.remember_here()
        raise AssertionError("should fail")
    except RobotError as e:
        assert "without a description" in str(e) and "timed out" in str(e), e
    o7 = store.get(7)
    assert not o7.ok and o7.photo and (store.root / o7.photo).exists()

    # 8. 拍照失敗：也存一筆
    be.fail_snapshot = True
    try:
        await sk.remember_here()
        raise AssertionError("should fail")
    except RobotError as e:
        assert "photo failed" in str(e), e
    be.fail_snapshot = False
    assert not store.get(8).ok
    print("  ✅ VLM 逾時、拍照失敗：都存一筆失敗紀錄（之後查得到原因）")

    # 9. 巡檢紀錄
    rid = store.start_run("inspection")
    store.end_run(rid, "partial", "room_205: no path (blocked)")

    # 10. recall：全部
    sk.pending_images.clear()
    out = await sk.recall(hours=24)
    assert "8 records" in out and "2 failed" in out, out
    assert "ANOMALIES: 走道上有一個大紙箱" in out and "NOT recorded" in out, out
    assert "patrol runs: 1 (partial 1)" in out and "room_205: no path" in out, out
    assert out.index("開會前") < out.index("多了兩個人"), "時間順序"
    imgs = sk.take_images()
    assert 1 <= len(imgs) <= memskill.MAX_PHOTOS and all(Path(p).exists() for p in imgs), imgs
    assert Path(imgs[0]) == store.abs_photo(store.get(5)), "最新的異常照片排第一"
    print("  ✅ recall：依時間列出、有異常和失敗、巡檢結果，附最相關的照片")

    # 11. recall：地點、關鍵字、沒有紀錄
    out = await sk.recall(hours=24, at_place="meeting_204")
    assert "3 records (meeting_204 3)" in out, out
    out = await sk.recall(hours=24, keyword="紙箱")
    assert "2 records" in out, out
    sk.take_images()
    store.end_run(rid, "partial", "x", t=time.time())
    store.db.execute("UPDATE patrol_runs SET started = started - 7200")
    store.db.execute("UPDATE observations SET t = t - 7200")
    store.db.commit()
    out = await sk.recall(hours=1)
    assert out.endswith("no records."), out
    print("  ✅ recall：只看某地點、關鍵字、時間範圍內沒紀錄")

    # 12. 保存期限：超過 30 天的紀錄和照片一起刪
    old = store.get(1)
    store.db.execute("UPDATE observations SET t = ? WHERE id = 1", (time.time() - 31 * 86400,))
    store.db.commit()
    assert store.prune() == 1 and store.get(1) is None and not (store.root / old.photo).exists()
    print("  ✅ 超過 30 天自動刪（紀錄＋照片）")

    # 13. 紀錄太多：只列有異常、變化、失敗的，加上每地點每天第一筆和最後一筆
    s2 = MemoryStore(OUT / "mem_many")
    t0 = time.time() - 3600
    for i in range(300):
        s2.add(t=t0 + i, source="patrol", place=f"p{i % 3}", heading_deg=0.0,
               report=report(f"r{i}", anomalies=["異常"] if i == 150 else []))
    shown = memskill._pick_lines(s2.query(0))
    assert len(shown) <= memskill.MAX_LINES and any(o.anomalies for o in shown), len(shown)
    s2.close()
    print("  ✅ 300 筆時只列重點（有異常的一定在）")

    # 截斷的照片（傳輸中斷）：並排、畫框照樣能畫，但不能打開 PIL 的全域設定；拍到截斷的要被認出來
    from PIL import ImageFile
    from robot.memory import side_by_side
    from robot.photo import photo_problem
    good = OUT / "good.jpg"
    PImage.effect_noise((320, 200), 64).convert("RGB").save(good, quality=90)
    cut = OUT / "cut.jpg"
    cut.write_bytes(good.read_bytes()[: len(good.read_bytes()) * 6 // 10])
    assert photo_problem(good) is None and "cut off" in photo_problem(cut), photo_problem(cut)
    side_by_side(cut, good, OUT / "sbs.jpg", "BEFORE", "NOW")
    assert (OUT / "sbs.jpg").exists() and ImageFile.LOAD_TRUNCATED_IMAGES is False, "只在並排時容忍"
    assert "cut off" in photo_problem(cut), "並排過之後照樣認得出截斷"
    real_snapshot = be.snapshot

    async def cut_snapshot(path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(cut.read_bytes())
        return Path(path)
    be.snapshot = cut_snapshot
    cap = await sk.skills["memory"].capture("manual")
    assert cap["error"] and "cut off" in cap["error"], cap["error"]
    be.snapshot = real_snapshot
    print("  ✅ 截斷的照片：認得出來（重拍、記錯誤）；並排照樣能畫，但不改 PIL 的全域設定")

    # 物件記憶：同名 1 m 內合併、遠的或不同名分開；沒看到標 missing；30 天沒看到就刪
    t0 = time.time()
    a = store.remember_object(name=" Red Fire Extinguisher. ", x=22.35, y=1.69, z=0.14, goal=(22.13, 1.14, 68.6),
                              place="back_corner", t=t0 - 3600, source="go_to_object", camera="left", score=0.72,
                              image="runs/object_images/a.jpg")
    o = store.get_object(a)
    assert o.name == "red fire extinguisher" and o.seen_count == 1 and o.status == "seen" and o.verified is None
    assert (o.goal_x, o.goal_y, o.goal_yaw) == (22.13, 1.14, 68.6) and o.first_seen == o.last_seen == t0 - 3600
    b = store.remember_object(name="red fire extinguisher", x=22.6, y=1.9, goal=(22.3, 1.3, 70.0),
                              place="back_corner", t=t0, source="look_for", verified=True)
    o = store.get_object(a)
    assert b == a and o.seen_count == 2 and (o.x, o.y) == (22.6, 1.9) and o.goal_yaw == 70.0, o
    assert o.first_seen == t0 - 3600 and o.last_seen == t0 and o.verified is True and o.source == "look_for"
    c = store.remember_object(name="red fire extinguisher", x=20.2, y=-7.3, goal=(20.0, -6.7, -90.0),
                              place="high_stools", t=t0 - 60)
    d = store.remember_object(name="red chair", x=22.5, y=1.7, goal=(22.0, 1.2, 60.0), t=t0 - 30)
    assert len({a, c, d}) == 3, "遠的、不同名的是不同東西"
    assert [x.id for x in store.objects("fire extinguisher")] == [a, c], "最近看到的在前"
    assert [x.id for x in store.objects()] == [a, d, c]
    assert [x.id for x in store.objects(since=t0 - 45)] == [a, d]
    store.mark_object_missing(c, t=t0 + 5)
    oc = store.get_object(c)
    assert oc.status == "missing" and oc.last_checked == t0 + 5 and oc.last_seen == t0 - 60
    assert c not in [x.id for x in store.objects()] and c in [x.id for x in store.objects(include_missing=True)]
    store.remember_object(name="red fire extinguisher", x=20.3, y=-7.2, goal=(20.0, -6.7, -90.0), t=t0 + 10)
    assert store.get_object(c).status == "seen", "又看到就恢復"
    old = store.remember_object(name="cardboard box", x=1.0, y=1.0, goal=(0.5, 1.0, 0.0), t=t0 - 31 * 86400)
    store.prune()
    assert store.get_object(old) is None and store.get_object(a) is not None
    # 舊的 memory.db（MIC 上那份沒有 objects 表）：打開就自動建好，原本的紀錄不動
    import sqlite3
    legacy = OUT / "legacy"
    legacy.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(legacy / "memory.db")
    db.executescript("CREATE TABLE observations (id INTEGER PRIMARY KEY, t REAL NOT NULL, run_id INTEGER, "
                     "source TEXT NOT NULL, place TEXT NOT NULL DEFAULT '', x REAL, y REAL, heading_deg REAL, "
                     "photo TEXT, ok INTEGER NOT NULL, error TEXT NOT NULL DEFAULT '', image_ok INTEGER, "
                     "summary TEXT NOT NULL DEFAULT '', people INTEGER, notable TEXT NOT NULL DEFAULT '[]', "
                     "anomalies TEXT NOT NULL DEFAULT '[]', changes TEXT NOT NULL DEFAULT '[]', prev_id INTEGER, "
                     "note TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT '');"
                     "CREATE TABLE patrol_runs (id INTEGER PRIMARY KEY, route TEXT NOT NULL, started REAL NOT NULL, "
                     "ended REAL, status TEXT NOT NULL DEFAULT 'running', note TEXT NOT NULL DEFAULT '');")
    db.execute("INSERT INTO observations (t, source, ok, summary) VALUES (?, 'patrol', 1, '舊紀錄')", (t0,))
    db.commit(); db.close()
    ls = MemoryStore(legacy)
    assert ls.objects() == [] and ls.get(1).summary == "舊紀錄"
    ls.remember_object(name="chair", x=0, y=0, goal=(0.5, 0, 180))
    assert len(ls.objects()) == 1
    ls.close()
    print("  ✅ 物件記憶：同名 1 m 內合併、遠的分開、沒看到標 missing、30 天刪；舊資料庫自動加表")

    store.close()
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

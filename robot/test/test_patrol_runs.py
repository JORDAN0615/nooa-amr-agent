"""巡檢趟次：list_patrol_runs 列出有幾趟（含「當天第幾次」），recall_patrol 只撈指定的一趟或幾趟（2026-12-04）。

資料：昨天 1 趟（#1）；今天 3 趟：#2 一張都沒拍到、#3 完整、#4 有一站沒到、204 有異常；#3 和 #4 之間有一筆手動紀錄。
不連車、不連模型。執行：uv run python -m robot.test.test_patrol_runs
"""
import asyncio
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image as PImage

from robot.agent import RobotSkills
from robot.memory import MemoryStore, SceneReport
from robot.skills import CATALOG, MOVING_TOOLS, OFFLINE_TOOLS

OUT = Path("runs/test_patrol_runs")


class FakeBe:
    connected = False                                  # 離線也要能用

    def __init__(self):
        self.cfg = {"agent_image_dir": str(OUT / "img"),
                    "memory": {"dir": str(OUT / "mem"), "retention_days": 30, "match_heading_deg": 30,
                               "match_dist_m": 1.0}}
        self.places = {}


def report(summary, people=0, anomalies=(), changes=()):
    return SceneReport(image_ok=True, summary=summary, people_count=people, notable=[], anomalies=list(anomalies),
                       changes=list(changes))


async def main():
    shutil.rmtree(OUT, ignore_errors=True)
    for name in ("list_patrol_runs", "recall_patrol"):
        assert name in OFFLINE_TOOLS and name not in MOVING_TOOLS and CATALOG[name].skill == "memory", name
    sk = RobotSkills(FakeBe(), llm=None, locator=object(), log=lambda *a: None)
    s: MemoryStore = sk.skills["memory"].store
    assert (await sk.call("list_patrol_runs", {})) == "no patrol runs stored"

    today = datetime.now().replace(hour=9, minute=0, second=0, microsecond=0)
    if datetime.now() < today + timedelta(hours=3):                    # 早上跑：整組往前一天，免得資料在未來
        today -= timedelta(days=1)
    yday = today - timedelta(days=1)
    n = [0]

    def add(run, t, place, heading, rep=None, prev=None, error="", source="patrol"):
        n[0] += 1
        photo = s.root / f"p{n[0]}.jpg"
        PImage.new("RGB", (64, 48), (n[0] * 20 % 255, 90, 90)).save(photo)
        return s.add(t=t.timestamp(), source=source, place=place, heading_deg=heading, photo=photo, report=rep,
                     error=error, prev_id=prev, run_id=run)

    # 昨天 #1：204 兩個方向、205 一個方向
    r1 = s.start_run("inspection", t=yday.timestamp())
    a0 = add(r1, yday, "meeting_204", 0, report("昨天 204 正面，門關著"))
    a90 = add(r1, yday + timedelta(seconds=20), "meeting_204", 92, report("昨天 204 側面，沒人"))
    b0 = add(r1, yday + timedelta(minutes=1), "room_205", -90, report("昨天 205 走道"))
    s.end_run(r1, "done", "", t=(yday + timedelta(minutes=3)).timestamp())
    # 今天 #2：一張都沒拍到（Nav2 沒起來）
    r2 = s.start_run("inspection", t=today.timestamp())
    long_note = "; ".join(f"{p}: Node /bt_navigator is not running. Ask a person to start it on the robot."
                          for p in ("meeting_204", "room_205", "seating"))
    s.end_run(r2, "partial", long_note, t=(today + timedelta(minutes=1)).timestamp())
    # 今天 #3：完整
    t3 = today + timedelta(hours=1)
    r3 = s.start_run("inspection", t=t3.timestamp())
    c0 = add(r3, t3, "meeting_204", 2, report("今天第二趟 204 正面", changes=["沒有變化"]), prev=a0)
    c90 = add(r3, t3 + timedelta(seconds=20), "meeting_204", 88, report("今天第二趟 204 側面，一人"), prev=a90)
    add(r3, t3 + timedelta(minutes=1), "room_205", -88, report("今天第二趟 205 走道"), prev=b0)
    s.end_run(r3, "done", "", t=(t3 + timedelta(minutes=3)).timestamp())
    # 手動紀錄（不屬於任何一趟）
    tm = today + timedelta(hours=1, minutes=30)
    man = add(None, tm, "meeting_204", 4, report("手動記的 204 正面，桌上有紙箱"), prev=c0, source="manual")
    # 今天 #4：204 有異常；205 沒到
    t4 = today + timedelta(hours=2)
    r4 = s.start_run("inspection", t=t4.timestamp())
    add(r4, t4, "meeting_204", 6, report("今天第三趟 204 正面", changes=["紙箱不見了"]), prev=man)
    add(r4, t4 + timedelta(seconds=20), "meeting_204", 91,
        report("今天第三趟 204 側面，玻璃前有行李箱", people=1, anomalies=["走道上有行李箱"],
               changes=["玻璃前多了行李箱"]), prev=c90)
    add(r4, t4 + timedelta(seconds=40), "meeting_204", -170, None, error="description failed: timed out")
    s.end_run(r4, "partial", "room_205: Nav2 cannot find a path to room_205", t=(t4 + timedelta(minutes=2)).timestamp())
    assert (r1, r2, r3, r4) == (1, 2, 3, 4)

    # 1. list_patrol_runs：新的在前、當天第幾次（沒拍到照片的也算）、每站幾張、異常幾張、問題說明（太長就截掉）
    out = await sk.call("list_patrol_runs", {})
    lines = out.splitlines()
    d, y = today.strftime("%m/%d"), yday.strftime("%m/%d")
    assert lines[0] == "4 patrol runs stored, newest first:", lines[0]
    assert lines[1].startswith(f"#4 {d} 第3次 11:00–11:02 inspection partial: 3 photos (meeting_204 3), "
                               "1 without a description, 1 with anomalies; notes: room_205: Nav2 cannot"), lines[1]
    assert lines[2].startswith(f"#3 {d} 第2次 10:00–10:03 inspection done: 3 photos (meeting_204 2, room_205 1)")
    assert lines[3].startswith(f"#2 {d} 第1次 09:00–09:01 inspection partial: 0 photos; notes: meeting_204: Node")
    assert lines[3].endswith("…") and len(lines[3]) < len(long_note), "列表裡太長的說明截掉"
    assert lines[4].startswith(f"#1 {y} 第1次 09:00–09:03 inspection done: 3 photos"), lines[4]
    out = await sk.call("list_patrol_runs", {"limit": 2})
    assert out.splitlines()[0] == "4 patrol runs stored; the newest 2, newest first:" and len(out.splitlines()) == 3
    print("  ✅ list_patrol_runs：新的在前；「當天第幾次」每一趟都算（沒拍到照片的也算）；每站幾張、異常、問題說明")

    # 2. 執行前檢查：編號要存在、最多 3 趟、要給數字
    chk = lambda r: sk.check("recall_patrol", {"runs": r}, None)
    assert chk("3") is None and chk("#3, #4") is None and chk("3 和 4") is None
    assert chk("9") == "no patrol run #9; stored runs: #1, #2, #3, #4 (see list_patrol_runs)", chk("9")
    assert chk("1,2,3,4") == "at most 3 runs at once"
    assert chk("") and chk("today").startswith("runs must be run numbers")

    # 3. 一趟沒照片：說沒照片、原因看說明
    out = await sk.call("recall_patrol", {"runs": "2"})
    assert out.startswith(f"patrol run #2 {d} 第1次") and long_note in out, "完整說明不截"
    assert out.endswith("None of these runs took any photos, so there are no records to report or compare; the "
                        "notes above say why.") and not sk.take_images()

    # 4. 一趟（#3）：只有 #3 的紀錄，依站、依方向；變化說明跟哪一趟比
    out = await sk.call("recall_patrol", {"runs": "3"})
    assert "今天第二趟 204 正面" in out and "今天第二趟 205 走道" in out
    for other in ("昨天", "今天第三趟", "手動記的"):
        assert other not in out, (other, out)
    assert "meeting_204:\n  facing 2° " in out and "room_205:\n  facing -88° " in out, out
    assert f"changes since {yday.strftime('%m/%d')} 09:00 (run #1): 沒有變化" in out, out
    assert len(sk.take_images()) == 2, "每站一張"
    print("  ✅ recall_patrol 一趟：只給那一趟；依站、依方向；變化說明標出跟哪一趟比；沒照片的趟說沒照片")

    # 5. 比較 #3、#4：同一站同一方向放在一起；#4 沒到 205；#4 正面上一張是手動紀錄（不在這次範圍）→ 不給 changes
    out = await sk.call("recall_patrol", {"runs": "4,3"})
    i3, i4 = out.index("patrol run #3"), out.index("patrol run #4")
    assert i3 < i4, "照編號排，早的在前"
    for other in ("昨天", "手動記的"):
        assert other not in out, (other, out)
    block = out[out.index("\nmeeting_204:"):out.index("\nroom_205:")]          # 各站的段落（標頭的說明也有站名）
    assert "  facing ~2°:\n    #3 " in block and "\n    #4 " in block.split("facing ~88°")[0], block
    assert "紙箱不見了" not in out, "#4 正面跟手動紀錄比的變化不給（比的不是 #3）"
    assert "玻璃前多了行李箱" in out and "(run #3)" in out, "#4 側面跟 #3 比的變化要給"
    assert "facing ~-170°:\n    #3: no photo of this view\n    #4 " in block and "NOT recorded" in block, block
    assert "\nroom_205:\n  #4: no photos at this stop\n  facing ~-88°:\n    #3 " in out, out
    imgs = sk.take_images()
    assert 1 <= len(imgs) <= 4 and all(Path(p).exists() for p in imgs) and "vs" in imgs[0].name, imgs
    w, h = PImage.open(imgs[0]).size
    assert w > h * 1.5, "並排（左右兩張）"
    print("  ✅ recall_patrol 比較：同站同方向放一起；缺的站、缺的方向寫出來；不混別趟和手動紀錄；附並排照片")

    # 6. 比較時其中一趟沒照片
    out = await sk.call("recall_patrol", {"runs": "2,4"})
    assert "took no photos: #2 (see the notes above)" in out and "今天第三趟 204 正面" in out
    sk.take_images()
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

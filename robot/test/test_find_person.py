"""find_person：YOLO 的人框 + VLM 確認哪些真的是人、哪個符合描述（2026-12-02）。

不連車：假的 backend 給照片、YOLO 框、追蹤器距離；VLM 換成照劇本回答的 picker。
執行：uv run python -m robot.test.test_find_person
"""
import asyncio
import shutil
from pathlib import Path

from PIL import Image as PImage

from robot import object_nav
from robot.agent import RobotSkills
from robot.skills.people import PersonPick

OUT = Path("runs/test_find_person")


class FakeBe:
    def __init__(self, boxes):
        self.cfg = {"agent_image_dir": str(OUT), "follow": {"pick_timeout_s": 5}}
        self.boxes = boxes

    async def snapshot(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        PImage.new("RGB", (960, 600), (90, 90, 90)).save(path)
        return path

    async def yolo_boxes(self):
        return {"width": 1920, "height": 1200, "boxes": self.boxes}

    async def people(self):
        return {"people": [{"id": int(b["id"]), "dist_m": 2.0} for b in self.boxes if str(b["id"]).isdigit()]}


def box(i, x1, x2, label="person", score=0.8):
    return {"id": str(i), "label": label, "score": score, "x1": x1, "y1": 200, "x2": x2, "y2": 1100}


def skills(boxes, answer=None):
    sk = RobotSkills(FakeBe(boxes), llm=None, locator=object(), log=lambda *a: None)
    seen = {}
    if answer is not None:
        async def picker(drawn, desc, info):
            seen.update(drawn=drawn, desc=desc, info=info)
            return answer
        sk.person_picker = picker
    return sk, seen


async def main():
    shutil.rmtree(OUT, ignore_errors=True)
    events = []
    object_nav.OBSERVERS.append(events.append)

    # 1. YOLO 說兩個人，VLM 看照片說 7 是椅子上的外套 → 只剩 3，直接選它
    sk, seen = skills([box(3, 800, 1100), box(7, 100, 300, score=0.4)],
                      PersonPick(real_ids=[3], chosen_id=3, reason="7 is a coat on a chair"))
    out = await sk.find_person()
    assert "chosen: person 3" in out and "not people (detector mistakes): 7" in out, out
    assert seen["desc"] == "" and [c["number"] for c in seen["info"]] == [3, 7] and seen["drawn"].exists()
    assert events[-1]["source"] == "vlm_person" and events[-1]["chosen"] == [800, 200, 1100, 1100]
    print(f"  ✅ 誤判的框被 VLM 去掉，只剩一個人就選它：{out}")

    # 2. 「綠色鞋子」：兩個真人，VLM 選 12
    sk, seen = skills([box(5, 100, 400), box(12, 1300, 1600)],
                      PersonPick(real_ids=[5, 12], chosen_id=12, reason="12 wears green shoes"))
    out = await sk.find_person("green shoes")
    assert seen["desc"] == "green shoes" and "chosen: person 12" in out, out
    print(f"  ✅ 照描述選人：{out}")

    # 3. 兩個真人、沒描述 → 不選（agent 要回頭問）
    sk, _ = skills([box(5, 100, 400), box(12, 1300, 1600)],
                   PersonPick(real_ids=[5, 12], chosen_id=None, reason="two people"))
    out = await sk.find_person()
    assert "chosen: none (several real people)" in out, out
    print(f"  ✅ 兩個人沒描述就不選：{out}")

    # 4. VLM 亂回不存在的編號／選了它判定不是人的 → 不採用
    sk, _ = skills([box(5, 100, 400)], PersonPick(real_ids=[5, 99], chosen_id=99, reason="bad"))
    out = await sk.find_person()
    assert "chosen: none" in out and "99" not in out.split(". Reason")[0], out
    print("  ✅ VLM 回不存在的編號不會被採用")

    # 5. 沒人／不是 person 的框 → 不呼叫 VLM
    sk, seen = skills([box(4, 100, 400, label="chair")], PersonPick(real_ids=[], chosen_id=None, reason=""))
    out = await sk.find_person()
    assert out.startswith("no people in view") and not seen, out
    print("  ✅ 沒有人框就直接說沒人")

    # 6. 沒有模型：一個人就選它，有描述就不選
    sk, _ = skills([box(8, 100, 400)])
    assert "chosen: person 8" in await sk.find_person()
    assert "chosen: none" in await sk.find_person("red hat")
    print("  ✅ 沒有模型時：一個人直接選，有描述不亂選")

    object_nav.OBSERVERS.remove(events.append)
    print("test_find_person 通過")


if __name__ == "__main__":
    asyncio.run(main())

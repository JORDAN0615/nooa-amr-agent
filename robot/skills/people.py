"""跟隨人 skill：看到哪些人、跟著某個編號的人。偵測、編號、安全規則都在車上
（car/nooa_follow 的 person_follower + yolo_ros），這裡只送指令、收狀態（Ros2Backend.people / follow_person）。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from nooa import Agent, Image, strategy
from nooa.strategies import PredictStrategy

from robot import object_nav
from robot.backend import RobotError
from robot.paths import project_path, stamp
from robot.model_call import model_call
from robot.skills.base import RobotSkill, Turn, tool


class PersonPick(BaseModel):
    real_ids: list[int] = Field(description="Numbers of the boxes that really are a person (not a coat on a chair, "
                                            "a box, a poster, a reflection).")
    chosen_id: int | None = Field(description="The number of the person who matches the request, or null if no "
                                              "description was given and there is not exactly one real person, or "
                                              "nobody matches.")
    reason: str


class PersonPicker(Agent):
    """You check a robot's person detections and pick the person the operator means."""

    @strategy(PredictStrategy())
    async def pick(self, image: Image, request: str, candidates: list[dict]) -> PersonPick:
        """`image` is the robot's front camera with numbered boxes from the person detector (YOLO). The detector
        sometimes boxes things that are not people (coats or bags on chairs, boxes, posters, monitors). The camera
        is at knee height, so a real person may show only legs or lower body; that still counts as a person.
        `candidates` lists each box: number, detector score, distance (m) and `position_in_photo`.
        `request` is how the operator described the person ("" if not described, e.g. 跟著我).
        - real_ids: the numbers that really show a person.
        - chosen_id: with a description (e.g. "green shoes", "穿白衣服的人"), the one real person that matches it;
          without a description, the only real person if exactly one; otherwise null. Never guess between two
          similar people: return null."""
        ...


def _box_side(x1: float, x2: float, width: int) -> str:
    f = (x1 + x2) / 2 / width
    return ("left edge" if f < 0.15 else "left" if f < 0.4 else "middle" if f <= 0.6 else
            "right" if f <= 0.85 else "right edge") + f" (x = {f:.0%} of width)"


def _side(bearing_deg: float) -> str:
    b = bearing_deg
    if abs(b) <= 15:
        return "straight ahead"
    return f"{abs(b):.0f}° to the {'left' if b > 0 else 'right'}"


class People(RobotSkill):
    """See people and follow one of them.

    - People get numbers (1號, 2號, …) from the tracker on the robot; the operator sees the same numbers on
      the camera view. 跟著 1 號 / follow person 1 → `follow_person` with `person_id` 1. Use the number the
      operator said; do not swap it for another person.
    - Following and walking over are DIFFERENT. `follow_person` is only for 跟著 / 跟隨 / follow (keep going
      after the person). 走到人旁邊 / 走過去找他 / 過來我這邊 / go to that person / come to me is a one-time
      approach: use `go_to_object` with object "person" (add what the operator said about them, e.g.
      "person in a blue shirt"), never `follow_person`.
    - 現在看到幾個人 / 誰在前面 → `find_person` (it checks the detections with the camera photo, so coats and
      boxes mistaken for people are dropped; it does not move). `list_people` is the raw tracker list.
    - 跟著我 / 跟著他 / 跟著穿綠色鞋子的人 (no number): call `find_person` first, with `description` = what the
      operator said about the person in short English ("green shoes", "white shirt"; "" for 跟著我 / 跟著他).
      It returns a chosen number → `follow_person` with that number right away, do not ask. No chosen number
      but several real people → `ask_operator` which one (name their numbers and positions). Nobody →
      `finish` saying so.
    - Set `minutes` only if the operator gave a time.
    - `follow_person` keeps running until the operator says stop, the person is lost, or the time limit; the
      robot code handles all of that. When it ends, report how it ended (`finish`); if the person was lost,
      say where they were last seen. Do not start following again unless the operator asks.
    """

    name = "people"
    title = "Following a person"

    @tool(moving=False)
    async def list_people(self) -> str:
        """The people the robot sees now, each with a number (1, 2, ...) given by the tracker on the robot,
        distance and direction."""
        ps = (await self.be.people())["people"]
        if not ps:
            return "no people in view now"
        return "people in view: " + "; ".join(
            f"person {p['id']}: {p['dist_m']:.1f} m away, {_side(p['bearing_deg'])}, at map ({p['x']}, {p['y']})"
            for p in ps)

    @tool(moving=False)
    async def find_person(self, description: Annotated[str, Field(description=(
            "short ENGLISH description of the person the operator means, e.g. 'green shoes', 'white shirt'; "
            "empty string if they did not describe anyone (跟著我 / 跟著他)."))] = "") -> str:
        """Check the person detections against the camera photo (drops things mistaken for people) and pick the
        person who matches `description` (or the only real person). Returns their tracker numbers. Does not move."""
        cfg = self.be.cfg["follow"]
        d = project_path(self.be.cfg.get("agent_image_dir", "runs/agent_images"))
        boxes = await self.be.yolo_boxes()       # 先拿框（小訊息），再拍照：不然框會卡在大張照片後面
        photo = await self.be.snapshot(d / f"{stamp()}_people.jpg")
        try:
            dist = {p["id"]: p for p in (await self.be.people())["people"]}
        except RobotError:
            dist = {}
        W, H = boxes.get("width", 1920), boxes.get("height", 1200)
        cands = [b for b in boxes.get("boxes", []) if b.get("label") == "person" and str(b.get("id", "")).isdigit()]
        if not cands:
            return "no people in view now (the person detector sees nobody)"
        info = [{"number": int(b["id"]), "score": b["score"],
                 "distance_m": b.get("dist_m") or (dist.get(int(b["id"])) or {}).get("dist_m"),
                 "position_in_photo": _box_side(b["x1"], b["x2"], W)} for b in cands]
        drawn = photo.with_name(photo.stem + "_cands.jpg")
        self._draw(photo, drawn, cands, W, H)
        ids = [c["number"] for c in info]
        pick = await self._pick(drawn, description, info)
        real = [i for i in pick.real_ids if i in ids]
        chosen = pick.chosen_id if pick.chosen_id in real else None
        self._notify(photo, description, cands, chosen, W, H, pick.reason)
        fake = [i for i in ids if i not in real]
        by = {c["number"]: c for c in info}
        desc = lambda i: f"person {i} ({by[i]['distance_m'] or '?'} m, {by[i]['position_in_photo'].split(' (')[0]})"
        out = [f"real people: {', '.join(desc(i) for i in real) or 'none'}"]
        if fake:
            out.append(f"not people (detector mistakes): {', '.join(str(i) for i in fake)}")
        out.append(f"chosen: person {chosen}" if chosen is not None else
                   ("chosen: none (nobody matches '" + description + "')" if description else
                    "chosen: none (" + ("several real people" if len(real) > 1 else "nobody") + ")"))
        return "; ".join(out) + f". Reason: {pick.reason}"

    async def _pick(self, drawn: Path, description: str, info: list[dict]) -> PersonPick:
        picker = getattr(self.ctx, "person_picker", None)          # 測試用：照劇本回答
        if picker is not None:
            return await picker(drawn, description, info)
        if self.ctx.llm is None:                                    # 沒有模型：全部當人，只有一個就選它
            ids = [c["number"] for c in info]
            return PersonPick(real_ids=ids, chosen_id=ids[0] if len(ids) == 1 and not description else None,
                              reason="no vision model; detector boxes taken as people")
        try:
            return await model_call(PersonPicker(llm=self.ctx.llm).pick(
                Image.from_file(str(drawn)), description, info), self.be.cfg["follow"].get("pick_timeout_s", 40))
        except Exception as e:
            ids = [c["number"] for c in info]
            return PersonPick(real_ids=ids, chosen_id=None, reason=f"vision check failed ({e!r}); not choosing")

    @staticmethod
    def _draw(photo: Path, out: Path, cands: list, W: int, H: int) -> None:
        from PIL import Image as PImage, ImageDraw, ImageFont
        from robot.photo import tolerate_truncated
        with tolerate_truncated():                   # 車上偶爾拍到結尾被截斷的 JPEG，照樣能畫（只在這裡容忍）
            im = PImage.open(photo).convert("RGB")
        sx, sy = im.width / W, im.height / H
        d = ImageDraw.Draw(im)
        fs = max(16, im.width // 25)
        try:
            font = ImageFont.load_default(size=fs)
        except TypeError:
            font = ImageFont.load_default()
        for b in cands:
            x1, y1, x2, y2 = b["x1"] * sx, b["y1"] * sy, b["x2"] * sx, b["y2"] * sy
            d.rectangle([x1, y1, x2, y2], outline=(0, 220, 255), width=max(3, im.width // 300))
            ty = y1 - fs - 8 if y1 - fs - 8 >= 0 else y1 + 4
            label = str(b["id"])
            d.rectangle([x1, ty, x1 + fs * 0.62 * len(label) + 10, ty + fs + 6], fill=(0, 220, 255))
            d.text((x1 + 5, ty), label, fill=(0, 0, 0), font=font)
        im.save(out)

    @staticmethod
    def _notify(photo: Path, description: str, cands: list, chosen, W: int, H: int, reason: str) -> None:
        """網頁 UI：跟 DINO 一樣顯示分析的那張照片和框（選中的人是金框）。"""
        box = lambda b: [b["x1"], b["y1"], b["x2"], b["y2"]]
        ch = next((box(b) for b in cands if str(b["id"]) == str(chosen)), None)
        ev = {"source": "vlm_person", "image": str(photo), "width": W, "height": H,
              "target": (f"person {chosen}" if chosen is not None else "person") + (f" · {description}" if description else ""),
              "chosen": ch, "error": None if chosen is not None else "no single match", "depth_m": None,
              "candidates": [{"box": box(b), "score": b["score"], "label": f"#{b['id']}"} for b in cands]}
        for fn in object_nav.OBSERVERS:
            try:
                fn(ev)
            except Exception:
                pass

    @tool(moving=True)
    async def follow_person(self, person_id: Annotated[int, Field(description=(
                                "the person's number from list_people (the operator says e.g. '1號' / "
                                "'person 1')."))],
                            minutes: Annotated[float | None, Field(description=(
                                "how long to follow at most, only if the operator said so."))] = None) -> str:
        """Keep following that person until the operator says stop, the person is lost, or the time limit.
        person_id must be a number the operator said or one from list_people."""
        if self.ctx.dry_run:
            ps = {p["id"]: p for p in (await self.be.people())["people"]}
            if person_id not in ps:
                raise RobotError(f"person {person_id} is not in view now (in view: {sorted(ps) or 'nobody'})")
            return f"[dry-run] would follow person {person_id} (now {ps[person_id]['dist_m']:.1f} m away)"
        cap = self.be.cfg["follow"]["max_minutes"]
        max_s = min(minutes or cap, cap) * 60
        seen = {"state": None}

        def on_status(st: dict) -> None:
            if st["state"] != seen["state"]:
                seen["state"] = st["state"]
                d = st.get("dist_m")
                self.ctx.log(f"[follow] {st['state']}" + (f"（離 {person_id} 號 {d} m）" if d is not None else "")
                             + (f"：{st['reason']}" if st.get("reason") else ""))
        st = await self.be.follow_person(person_id, max_s, on_status=on_status)
        text = (f"followed person {person_id} for {st['elapsed_s']:.0f} s; ended: {st['state']} "
                f"({st['reason']})")
        if st["state"] in ("stopped", "lost", "timeout"):  # 正常的結束方式
            return text
        raise RobotError(text)

    def check_follow_person(self, args: dict, turn: Turn) -> str | None:
        cap = self.be.cfg.get("follow", {}).get("max_minutes", 5)
        m = args.get("minutes")
        if m is not None and not (0 < m <= cap):
            return f"minutes must be between 0 and {cap}"
        return None

"""找東西 skill：三顆相機一起找物體（前方優先）、走到物體前；記住找過的東西，下次問過操作員後直接開過去。
真正做事的是 robot/object_nav.py（偵測、深度、停車點）；物件記憶的資料表在 robot/memory.py（objects）。

物件記憶（Jordan 2026-12-11 定的）：
  - 審核員確認過（verified）的東西都記；審核員順便判斷固定（fixed）或會搬動（movable）。
  - 會搬動的超過一天沒再看到就不信；固定的一直信，直到巡檢連續 miss_limit 次在該看到的方向沒看到。
  - 開過去之前一定先問操作員（offer_known_object → ask_operator → 操作員同意 → go_to_known_object）。
  - 到了沒看到：直接回報、停，標 missing；不自己去別的地方找。
  - 巡檢每拍一張，就用偵測器看附近已知的東西還在不在（只比方向，不用深度）。
  - 巡檢發現新東西（2026-12-11）：每張照片另外拍一組有深度的；VLM 描述照片時順便列最多 3 個英文東西名稱，
    DINO 框 + 深度算座標，一張照片的框一次審完（BatchChecker），通過的記下來（source = patrol）。
    在背景做，不拖巡檢；附近已經有同一種東西的不重審（巡檢確認已經更新它了）。
"""
from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from typing import Annotated

from pydantic import Field

from robot.backend import RobotError
from robot.memory import ObjRec, object_kind, object_trust
from robot import object_nav
from robot.object_nav import NotFound, ParsedQuery, go_to_object, load_capture
from robot.paths import project_path
from robot.skills.base import RobotSkill, Turn, tool

OBJECT = Field(description="short ENGLISH description of a thing, e.g. 'water bottle on the floor'.")
OBJECT_ID = Field(description="offer_known_object / go_to_known_object: the id from `known_objects`.")

DEFAULTS = {
    "movable_hours": 24,          # 會搬動的東西超過幾小時沒再看到就不信（Jordan：一天）
    "offer_valid_min": 10,        # 問過操作員之後幾分鐘內可以出發
    "list_max": 30,               # 給模型看的已知物件最多幾筆（可信的、固定的在前；同一地點同一種只留最新的）
    "near_place_m": 3.0,          # 物件「在哪個地點附近」：停車點離有名字地點多近才算
    "recheck": {
        "enabled": True,
        "range_m": 4.0,           # 只確認這麼近的（遠的偵測不穩：15 m 外的滅火器分數 0.29）
        "hfov_deg": 104,          # ZED X 1920x1200 fx≈746 → 水平視角約 104°
        "edge_margin_deg": 8,     # 太靠畫面邊緣的不算「該看到」
        "bearing_tol_deg": 15,    # 框的方向跟預期差多少內算看到（實測 back_corner 8 張平均差 5°、最大 11°）
        "miss_limit": 2,          # 連續幾次該看到卻沒看到才標 missing
        "threshold": 0.25,
        "timeout_s": 10,
    },
    "discover": {
        "enabled": True,
        "max_objects": 3,         # 每張照片最多審幾個東西（VLM 列的前幾個）
        "skip_known_m": 1.0,      # 候選離已知的同一種東西這麼近：當成同一個，不重審
        "review_timeout_s": 120,  # 一次審一張照片的框（實測 4 個框中位數 36 s，三張同時審）
        "concurrency": 1,         # 同時最多幾張在審（不要搶操作員的規劃模型）
        "keep_depth": False,      # 審完刪掉深度檔（一張約 9 MB，每小時巡檢一天會累積好幾 GB）
    },
}


def _ang(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class Objects(RobotSkill):
    """Find things (box, bottle, chair...) with the robot's cameras, and drive to them. Things are not named
    places.

    - `object` must be a short English noun phrase with visual attributes: "blue water bottle",
      "red chair", "cardboard box".
    - Add where it is only if the operator said so: "water bottle on the floor", "cup on the table".
    - A person counts as a thing for walking over once: 走到人旁邊 / 過來我這邊 → `go_to_object` with
      "person" (it stops in front of them and does not keep following; following is `follow_person`).
    - The robot searches its FRONT camera first; if the thing is not there, its LEFT and RIGHT cameras.
      Together they see about 290° around the robot, but not straight behind it. The result says which
      camera saw it. You do not need to turn the robot before `look_for` / `go_to_object`.
    - If the thing is not found, report that; do not search by driving around unless asked.
    - Things found before are in `known_objects` (the code records every verified find). Match the operator's
      words to a `name` yourself (滅火器 = fire extinguisher, 垃圾桶 = trash can); the same kind of thing can
      appear more than once (several chairs) — prefer the one the operator described, else the newest.
    - Taking the operator to a thing (帶我去找滅火器 / 帶我去垃圾桶那邊 / 去找紙箱):
      1. `go_to_object` from here first (it may be in view).
      2. If it is not found and a matching entry in `known_objects` is trusted: `offer_known_object` with its
         id, then `ask_operator` with the question that result gives (where and when it was seen, shall we
         go). Do not drive in this request.
      3. When the operator agrees in the next request (好 / 可以 / 走 / yes): `go_to_known_object` with the
         same id. It drives there and checks with the cameras. Then `finish` with what it found.
      4. If no entry matches, or the match is not trusted, or the operator declines: do not drive. Check
         memory: `recall` with `keyword` = the shortest Traditional Chinese word a photo description would use
         (滅火器, 背包, 箱, 瓶, 椅子), `hours` = the period the operator gave or 72, no `at_place`; you may
         `recall` ONCE more with one other common word (滅火器 → 消防). `finish` saying where and when it was
         last seen or recorded (and why_not, if an entry was not trusted). Do not drive to look for it.
      5. If `go_to_known_object` fails or the thing is not there any more, `finish` and say so. Do not drive
         anywhere else to look unless the operator asks.
    - 某某在哪 / 有沒有看到 X (only asking, not to go): `look_for`; if it is not found, answer from
      `known_objects` (where, when, trusted or not), then `recall` as in step 4 if there is no entry. Do not
      move.
    """

    name = "objects"
    title = "Finding things"

    def __init__(self, ctx):
        super().__init__(ctx)
        self._offers: dict[int, float] = {}       # object id → 問操作員的時間（offer_known_object）
        self._disc_sem: asyncio.Semaphore | None = None

    # ── 設定、資料庫 ─────────────────────────────────────────────
    @property
    def cfg(self) -> dict:
        c = dict(DEFAULTS)
        user = self.be.cfg.get("object_memory") or {}
        c.update({k: v for k, v in user.items() if k not in ("recheck", "discover")})
        for k in ("recheck", "discover"):
            c[k] = {**DEFAULTS[k], **(user.get(k) or {})}
        return c

    @property
    def store(self):
        return self.ctx.skills["memory"].store

    def _near(self, x: float, y: float) -> str:
        """停車點最近的有名字地點（near_place_m 內），沒有就 ''。"""
        best = min(((n, math.dist((x, y), (p["x"], p["y"]))) for n, p in self.be.places.items()),
                   key=lambda t: t[1], default=None)
        return best[0] if best and best[1] <= self.cfg["near_place_m"] else ""

    def _remember(self, fix, source: str) -> int | None:
        """審核員確認過的才記；記不起來（資料庫壞掉）不影響找東西本身。"""
        if fix.verified is not True:
            return None
        try:
            g, r = fix.goal, fix.robot
            img = Path(fix.image)
            try:
                img = img.resolve().relative_to(project_path("."))
            except ValueError:
                pass
            mob = None if fix.stays_put is None else ("fixed" if fix.stays_put else "movable")
            return self.store.remember_object(
                name=fix.target, x=fix.object_map[0], y=fix.object_map[1], z=fix.object_base[2],
                goal=(g.x, g.y, g.yaw_deg), place=self._near(g.x, g.y), source=source, camera=fix.camera,
                score=fix.score, verified=True, image=str(img), mobility=mob, seen=(r.x, r.y, r.yaw_deg))
        except Exception as e:
            self.ctx.log(f"[objects] 記不起來（不影響這次的結果）：{e!r}")
            return None

    def _entry(self, o: ObjRec, now: float) -> dict:
        why = object_trust(o, now, self.cfg["movable_hours"])
        d = {"id": o.id, "name": o.name, "near": o.place or f"({o.goal_x:.1f}, {o.goal_y:.1f})",
             "last_seen": o.when, "mobility": o.mobility, "trusted": why is None}
        if why:
            d["why_not"] = why
        return d

    def known_list(self) -> list[dict]:
        """給模型看的已知物件（Observation.known_objects）：可信的在前（固定的最前），同一地點同一種東西只留最新的
        一筆（巡檢會記下很多椅子），最多 list_max 筆。資料庫打不開就空的，不擋整句話。"""
        try:
            now = time.time()
            seen, rows = set(), []
            for o in self.store.objects(include_missing=True):           # 最近看到的在前
                key = (object_kind(o.name), o.place or f"{o.goal_x:.0f},{o.goal_y:.0f}")
                if key not in seen:
                    seen.add(key)
                    rows.append(self._entry(o, now))
            rows.sort(key=lambda e: (not e["trusted"], e["mobility"] != "fixed"))   # sort 是穩定的：同組照時間
            return rows[: self.cfg["list_max"]]
        except Exception as e:
            self.ctx.log(f"[objects] 讀不到物件記憶：{e!r}")
            return []

    # ── 找東西 ───────────────────────────────────────────────────
    @tool(moving=False)
    async def look_for(self, object: Annotated[str, OBJECT]) -> str:
        """Look for a thing with all three cameras (front preferred) and report where it is,
        without moving. Use when the operator only asks whether/where something is."""
        fix = await go_to_object(self.be, self.ctx.locator, object, go=False, log=self.ctx.log)
        oid = None if self.ctx.dry_run else self._remember(fix, "look_for")
        s = fix.summary()
        return (f"found '{object}' with the {fix.camera} camera, {math.hypot(*fix.object_base[:2]):.2f} m away ({fix.object_base[0]:.2f} m "
                f"ahead, {fix.object_base[1]:+.2f} m left), {fix.object_base[2]:.2f} m above the floor, at map "
                f"{tuple(s['object_map'])}; image {fix.image}" + (f"; remembered as known object #{oid}" if oid else ""))

    @tool(moving=True)
    async def go_to_object(self, object: Annotated[str, OBJECT]) -> str:
        """Find a thing with all three cameras (front preferred) and drive to stop in front of
        it, facing it."""
        if self.ctx.dry_run:
            fix = await go_to_object(self.be, self.ctx.locator, object, go=False, log=self.ctx.log)
            g = fix.goal
            return f"[dry-run] found '{object}' with the {fix.camera} camera; would stop at ({g.x:.2f}, {g.y:.2f}, {g.yaw_deg:.0f}°) facing it"
        holder = {}

        async def once():
            holder["fix"] = await go_to_object(self.be, self.ctx.locator, object, go=True, log=self.ctx.log)
        r = await self.ctx.drive(once, f"'{object}'")
        fix = holder["fix"]
        oid = self._remember(fix, "go_to_object")
        g = fix.goal
        return (f"{r}: stopped at ({g.x:.2f}, {g.y:.2f}, {g.yaw_deg:.0f}°) facing it (seen by the {fix.camera} camera)"
                + (f"; remembered as known object #{oid}" if oid else ""))

    # ── 已知的東西：先問，再開過去 ───────────────────────────────
    def _known(self, object_id: int) -> tuple[ObjRec | None, str | None]:
        o = self.store.get_object(int(object_id))
        if o is None:
            return None, f"there is no known object #{object_id}; use an id from `known_objects`"
        why = object_trust(o, None, self.cfg["movable_hours"])
        if why:
            return o, f"known object #{o.id} ({o.name}) is not trusted: {why}. Do not drive there; tell the operator."
        return o, None

    @tool(moving=False)
    async def offer_known_object(self, object_id: Annotated[int, OBJECT_ID]) -> str:
        """Before driving to a known object: check that its record can be trusted and get the question to ask
        the operator. Does not move. Next, `ask_operator` with that question."""
        o, why = self._known(object_id)
        if why:
            raise RobotError(why)
        self._offers[o.id] = time.time()
        where = o.place or f"map ({o.x:.1f}, {o.y:.1f})"
        kind = "it usually stays there" if o.mobility == "fixed" else "it can be moved, but was seen within a day"
        return (f"known object #{o.id} '{o.name}': last seen {o.when} near {where} ({kind}; seen {o.seen_count} "
                f"time(s)). Now ask the operator, in their language, whether to drive there, e.g. "
                f"「上次 {o.when} 在 {where} 看到{o.name}，要帶你過去嗎？」 If they agree in the next request, "
                f"use go_to_known_object with object_id={o.id}.")

    def check_go_to_known_object(self, args: dict, turn: Turn) -> str | None:
        try:
            oid = int(args["object_id"])
        except (TypeError, ValueError):
            return "object_id must be a number from `known_objects`"
        _, why = self._known(oid)
        if why:
            return why
        t = self._offers.get(oid)
        if t is None or time.time() - t > self.cfg["offer_valid_min"] * 60:
            return (f"ask the operator first: call offer_known_object with object_id={oid}, then ask_operator; "
                    "drive only after they agree")
        if not turn.earlier or not str(turn.earlier[-1].outcome).startswith("asked:"):
            return ("the operator has not been asked yet: after offer_known_object, use ask_operator and wait for "
                    "their answer in the next request")
        return None

    @tool(moving=True)
    async def go_to_known_object(self, object_id: Annotated[int, OBJECT_ID]) -> str:
        """Drive to where a known object was seen (only after offer_known_object and the operator agreed), then
        look for it with the cameras. If it is not there, the record is marked missing and the robot stays."""
        o, why = self._known(object_id)
        if why:
            raise RobotError(why)
        self._offers.pop(o.id, None)               # 一次同意只能開一趟
        label = f"known object #{o.id} '{o.name}'"
        if self.ctx.dry_run:
            return f"[dry-run] would drive to ({o.goal_x:.2f}, {o.goal_y:.2f}, {o.goal_yaw:.0f}°) for {label} and look"
        try:
            r = await self.ctx.drive(lambda: self.be.navigate_pose(o.goal_x, o.goal_y, o.goal_yaw), label)
        except RobotError as e:
            # 算過的停車點開不到：改去當初看到它時車子停的位置（那裡開得到、看得到它），只試一次
            if o.seen_x is None or getattr(self.be, "estopped", False) or not self.be.localization_health()["ok"]:
                raise
            self.ctx.log(f"[objects] {label} 的停車點開不到（{e}），改去當初看到它的位置")
            r = await self.ctx.drive(lambda: self.be.navigate_pose(o.seen_x, o.seen_y, o.seen_yaw),
                                     f"the spot where {label} was seen") + " (its usual stop point failed)"
        try:
            fix = await go_to_object(self.be, self.ctx.locator, o.name, go=False, log=self.ctx.log)
        except (NotFound, RobotError) as e:
            self.store.mark_object_missing(o.id)
            return (f"{r}, but the cameras do not see '{o.name}' here now ({e}). Known object #{o.id} is now "
                    f"marked missing (last seen {o.when}). The robot stays here.")
        if fix.verified is not True:
            return (f"{r}; the cameras found something that may be '{o.name}', but it was not verified "
                    f"({fix.reason}). The record was not changed.")
        if math.dist(fix.object_map, (o.x, o.y)) > 1.5:
            note = (f" It is {math.dist(fix.object_map, (o.x, o.y)):.1f} m from where it was recorded, so it may be "
                    "another one of the same kind.")
        else:
            note = ""
        self._remember(fix, "go_to_known_object")
        d = math.hypot(*fix.object_base[:2])
        return f"{r}; confirmed '{o.name}' is here, {d:.1f} m away, seen by the {fix.camera} camera.{note}"

    # ── 巡檢順便確認 ─────────────────────────────────────────────
    async def recheck(self, cap: dict) -> dict:
        """巡檢的一張照片（Memory.capture 的結果）：附近、該在畫面裡的已知東西，偵測器看到了沒。
        只比方向（巡檢照片沒有深度）。回傳 {"seen": [id…], "missed": [id…], "missing": [id…]}。"""
        out = {"seen": [], "missed": [], "missing": []}
        rc = self.cfg["recheck"]
        c = cap.get("common") or {}
        x, y, h = c.get("x"), c.get("y"), c.get("heading_deg")
        detect = getattr(self.ctx.locator, "detect", None)
        if not rc["enabled"] or cap.get("error") or None in (x, y, h) or detect is None:
            return out
        half = rc["hfov_deg"] / 2 - rc["edge_margin_deg"]
        todo = []
        for o in self.store.objects(include_missing=True):
            d = math.dist((x, y), (o.x, o.y))
            rel = _ang(math.degrees(math.atan2(o.y - y, o.x - x)) - h)
            if d <= rc["range_m"] and abs(rel) <= half:
                todo.append((o, rel))
        photo = cap["photo"]
        for o, rel in todo:
            try:
                resp = await detect(photo, o.name, rc["threshold"], rc["timeout_s"])
            except Exception as e:                   # 偵測服務掛掉：不算沒看到
                self.ctx.log(f"[objects] 巡檢確認 #{o.id} {o.name} 時偵測服務沒回應：{e!r}")
                continue
            w = resp.get("width") or 1920
            fx = (w / 2) / math.tan(math.radians(rc["hfov_deg"] / 2))
            kind = object_kind(o.name)
            bearings = [math.degrees(math.atan((w / 2 - (b["box"][0] + b["box"][2]) / 2) / fx))
                        for b in resp.get("boxes", []) if kind in str(b.get("label", "")).lower().split()]
            if any(abs(_ang(bb - rel)) <= rc["bearing_tol_deg"] for bb in bearings):
                self.store.object_seen_again(o.id, image=str(photo))
                out["seen"].append(o.id)
                self.ctx.log(f"[objects] 巡檢看到 #{o.id} {o.name}（預期 {rel:+.0f}°）")
            else:
                st = self.store.object_missed(o.id, rc["miss_limit"])
                out["missed"].append(o.id)
                if st == "missing" and o.status != "missing":
                    out["missing"].append(o.id)
                self.ctx.log(f"[objects] 巡檢在 {rel:+.0f}° 沒看到 #{o.id} {o.name}"
                             f"（框的方向 {[round(b) for b in bearings]}）" + ("，標 missing" if st == "missing" else ""))
        return out

    # ── 巡檢發現新東西 ───────────────────────────────────────────
    def _discover_on(self) -> bool:
        return (self.cfg["discover"]["enabled"] and not self.ctx.dry_run
                and hasattr(self.ctx.locator, "candidates") and hasattr(self.ctx.locator, "review_many"))

    async def capture_depth(self, camera: str | None) -> Path | None:
        """巡檢每張照片同時拍一組有深度的（算座標用），存在 object_images。回傳 *_rgbd.json；失敗或沒開就 None，
        不影響巡檢本身。"""
        if not self._discover_on():
            return None
        cfg = {**object_nav.DEFAULTS, **self.be.cfg.get("object_nav", {})}
        try:
            cap = await object_nav._capture(self.be, cfg, self.ctx.log, camera)
        except Exception as e:
            self.ctx.log(f"[objects] 巡檢拍深度失敗（{camera or 'default'} 相機），這張不找新東西：{e}")
            return None
        color = Path(cap["color_path"])
        meta = color.with_name(color.name.replace("_color.jpg", "_rgbd.json"))
        return meta if meta.exists() else None

    async def discover(self, described, meta: Path | None) -> dict:
        """described：這張巡檢照片的描述（Memory.describe_and_store 的 future，Obs.objects 是 VLM 列的東西）。
        meta：capture_depth 拍的那組。每個東西：DINO 框 + 深度 → 最好的一個框；一張照片的框一次審完；通過的記下來。
        回傳 {"found": [(id, name)…], "rejected": [(name, seen_as)…], "skipped": [name…]}；出錯只記 log。"""
        out = {"found": [], "rejected": [], "skipped": []}
        dc = self.cfg["discover"]
        keep_color = False
        try:
            obs = await described
            names = [n.strip() for n in (getattr(obs, "objects", None) or []) if n and n.strip()][: dc["max_objects"]]
            if meta is None or not obs.ok or not names:
                return out
            if self._disc_sem is None:
                self._disc_sem = asyncio.Semaphore(int(dc["concurrency"]))
            async with self._disc_sem:
                cfg = {**object_nav.DEFAULTS, **self.be.cfg.get("object_nav", {})}
                cap = await asyncio.to_thread(load_capture, meta)
                loc = self.ctx.locator
                known = self.store.objects(include_missing=True)
                tops = []
                for name in names:
                    try:
                        rec = await loc.candidates(cap, name, self.be, cfg, self.ctx.log,
                                                   q=ParsedQuery(noun=name, on_floor=False))
                    except Exception as e:
                        self.ctx.log(f"[objects] 巡檢找「{name}」失敗：{e}")
                        continue
                    if not rec["kept"]:
                        continue
                    c = max(rec["kept"], key=lambda k: k["score"])
                    pos = c["fix"].object_map
                    if any(object_kind(o.name) == object_kind(name) and math.dist(pos, (o.x, o.y)) <= dc["skip_known_m"]
                           for o in known):
                        out["skipped"].append(name)
                        continue
                    tops.append({**c, "label": name})
                if not tops:
                    return out
                verdicts = await loc.review_many(cap["color_path"], tops, dc["review_timeout_s"])
                for c, v in zip(tops, verdicts):
                    if not v["ok"]:
                        out["rejected"].append((c["label"], v.get("seen_as") or v.get("note", "")))
                        continue
                    fix = c["fix"]
                    fix.target, fix.score, fix.verified, fix.stays_put = c["label"], c["score"], True, v["stays_put"]
                    fix.reason = f"patrol: detector {c['label']} {c['score']}; reviewed: {v['seen_as']}"
                    oid = self._remember(fix, "patrol")
                    if oid:
                        out["found"].append((oid, c["label"]))
                        keep_color = True
                for oid, name in out["found"]:
                    self.ctx.log(f"[objects] 巡檢發現並記下 #{oid} {name}")
                for name, why in out["rejected"]:
                    self.ctx.log(f"[objects] 巡檢看到的「{name}」沒通過審核：{why}")
            return out
        except Exception as e:
            self.ctx.log(f"[objects] 巡檢發現物件出錯：{e!r}")
            return out
        finally:
            if meta is not None and not dc["keep_depth"]:
                self._cleanup(meta, keep_color)

    @staticmethod
    def _cleanup(meta: Path, keep_color: bool) -> None:
        """刪掉巡檢拍的深度組（深度檔很大）；有記下東西就留彩色照片當證據。"""
        stem = meta.name[: -len("_rgbd.json")]
        for suffix in ("_depth.bin", "_rgbd.json") + (() if keep_color else ("_color.jpg", "_color_review.jpg")):
            (meta.parent / f"{stem}{suffix}").unlink(missing_ok=True)

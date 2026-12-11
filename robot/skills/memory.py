"""記憶 skill：拍照請 VLM 描述後存起來（remember_here），之後依時間、地點、關鍵字撈出來整理（recall）。
資料庫和 VLM 描述在 robot/memory.py；巡檢（之後的階段）也會用這裡的 observe()。"""
from __future__ import annotations

import asyncio
import re
import time
from collections import Counter
from pathlib import Path
from typing import Annotated

from pydantic import Field

from nooa import Image

from robot.backend import RobotError
from robot.memory import MemoryStore, Obs, SceneDescriber, SceneReport, heading_diff, side_by_side
from robot.model_call import model_call
from robot.paths import project_path
from robot.photo import photo_problem
from robot.skills.base import RobotSkill, Turn, tool

MAX_LINES = 200          # recall 一次最多列幾筆（三天巡檢約 3 站 × 4 面 × 8 次 × 3 天 = 288）
MAX_PHOTOS = 4           # recall 附給規劃模型看的照片
MAX_COMPARE_RUNS = 3     # recall_patrol 一次最多撈幾趟（太多模型整理不完）
LIST_NOTE_CHARS = 160    # list_patrol_runs 每趟的問題說明最多幾個字（完整的在 recall_patrol）


class Memory(RobotSkill):
    """Remember what the robot sees, and answer questions about the past from those records.

    - 記一下 / 拍照存起來 / 記錄這裡現在的狀況 → `remember_here`: one photo of the current view, described and
      stored with the time and place. It does not move. Put why the operator wants it in `note` (short).
    - Patrol runs (巡檢報告 / 巡檢紀錄 / 上次巡檢 / 有幾次巡檢 / 今天第一次巡檢 / 比較兩次巡檢):
      1. `list_patrol_runs`, unless the operator already gave run numbers (#5). Each run has a number (#id) and
         a label like `12/04 第2次` = the 2nd run that day, counting every run, including runs that took no
         photos. 今天第一次 = today's 第1次; 上次 / 最近一次 = the newest run.
      2. `recall_patrol` with the run numbers you chose: one run for a report, or two or three runs in ONE call
         to compare them. It returns only those runs, never records from other runs. A report without saying
         which run → the newest run.
      3. `finish` in the operator's language. Say which run(s) you used (#id, 第N次, date and time). One run:
         per stop, what it looked like, people, anomalies, changes since the photo before, and stops missed and
         why. Several runs: per stop and direction, what differs between the runs (people, objects, doors,
         lights, anomalies), and stops a run missed. If a run you were asked about took no photos, say so and
         why, and offer the nearest runs that do have photos (by number and time); do not quietly use other
         runs instead.
    - Other questions about the past (之前 / 這幾天 / 昨天 / 204 早上有人嗎 / 有沒有異常 / 紙箱) → `recall`
      with `hours` covering the period (這三天 = 72, 今天 = hours since midnight, 這週 = 168), `at_place` for
      one place, `keyword` (Traditional Chinese, e.g. 紙箱, 門) for one thing. Then `finish` with an organized
      summary in the operator's language: per place, what it looked like and what changed over time, every
      anomaly with its time, and patrol stops that were missed and why. Use only what `recall` returned; if
      there are no records, say so. Do not call `recall` again for the same question (except as the
      Finding things rules say, when looking for a thing to go to or locate).
    - `recall` records only say where the robot was when it saw something (a place name or a spot). To take the
      operator to a thing, follow the Finding things rules (`known_objects`, `offer_known_object`, ask first);
      never `go_to_place` or `go_to_pose` to a place or spot from a record to look for a thing.
    - `recall` and `recall_patrol` attach the most relevant photos to your next step (when comparing runs: the
      same view from two runs side by side, earlier run left); mention what they show only if it helps.
    - `look` is for "what is in front now" and stores nothing.
    """

    name = "memory"
    title = "Remembering and recalling"

    # ── 共用 ─────────────────────────────────────────────────────
    @property
    def cfg(self) -> dict:
        return self.be.cfg.get("memory") or {}

    @property
    def store(self) -> MemoryStore:
        s = getattr(self, "_store", None)
        if s is None:
            s = self._store = MemoryStore.from_cfg(self.cfg)
        return s

    async def _describe(self, image: Path, place: str, heading: str, before: str) -> SceneReport:
        fake = getattr(self.ctx, "scene_describer", None)              # 測試用：照劇本回答
        if fake is not None:
            return await fake(image, place, heading, before)
        if self.ctx.llm is None:
            raise RobotError("no vision model connected")
        return await model_call(SceneDescriber(llm=self.ctx.llm).describe(
            Image.from_file(str(image)), place, heading, before), self.cfg.get("describe_timeout_s", 90))

    async def observe(self, source: str, note: str = "", run_id: int | None = None,
                      place: str | None = None) -> Obs:
        """拍一張 → 跟同地點同朝向的上一筆並排 → VLM 描述 → 存。拍照或描述失敗也存一筆（ok=False）。"""
        return await self.describe_and_store(await self.capture(source, note, run_id, place))

    def _camera_yaw(self, camera: str) -> float:
        """相機相對車頭的朝向（度，90 = 車子左邊）：perceptor.yaml camera_profiles 的 color_mount 第 5 個值；
        前相機只寫了 3 個值 = 0。"""
        try:
            m = self.be.camera_profile(camera).get("color_mount") or []
        except Exception:
            return 0.0
        return float(m[4]) if len(m) >= 5 else 0.0

    async def capture(self, source: str, note: str = "", run_id: int | None = None,
                      place: str | None = None, camera: str | None = None) -> dict:
        """只拍照（車子要停在那個方向的時候）；描述可以之後再做（巡檢時邊開往下一站邊描述）。
        camera：None = 預設那顆；front / left / right = 那顆相機，朝向記成那顆相機在地圖上看的方向
        （車頭朝向 + 安裝角度），所以「跟上一次比」會找同一顆相機、同方向的那張。"""
        st = self.ctx.state()
        t = time.time()
        place = st.get("place") or "" if place is None else place
        x, y, yaw = st.get("x"), st.get("y"), st.get("yaw_deg")
        if camera is not None:
            if yaw is not None:
                yaw = (yaw + self._camera_yaw(camera) + 180.0) % 360.0 - 180.0
            note = "; ".join(n for n in (f"{camera} camera", note) if n)
        common = dict(t=t, source=source, place=place, x=x, y=y, heading_deg=yaw, run_id=run_id, note=note)
        s = self.store
        photo = s.photo_path(t, place, yaw, camera or "")
        err = None
        for _ in range(2):                                           # 傳輸中斷的壞照片：重拍一次
            try:
                if camera is None:
                    await self.be.snapshot(photo)
                else:
                    await self.be.snapshot(photo, camera=camera)
                why = photo_problem(photo)                       # 不靠 PIL 的全域設定（robot/photo.py）
                if why:
                    raise RobotError(why)
                err = None
                break
            except Exception as e:
                err = e
        return {"common": common, "photo": photo, "camera": camera,
                "error": None if err is None else f"photo failed: {err}"}

    async def describe_and_store(self, cap: dict, sem: asyncio.Semaphore | None = None) -> Obs:
        """capture() 拍的那張：找上一筆、並排、VLM 描述、存。sem：同時最多幾個描述在跑（巡檢用）。"""
        s, common, photo = self.store, cap["common"], cap["photo"]
        if cap["error"]:
            oid = s.add(**common, photo=photo if photo.exists() else None, error=cap["error"])
            return s.get(oid)
        t, place, x, y, yaw = (common[k] for k in ("t", "place", "x", "y", "heading_deg"))
        prev = s.previous(place, x, y, yaw, before_t=t)
        image, before = photo, ""
        if prev is not None:
            image = side_by_side(s.abs_photo(prev), photo, self._tmp(photo.stem + "_vs_prev.jpg"),
                                 f"BEFORE {prev.when}", f"NOW {time.strftime('%m/%d %H:%M', time.localtime(t))}")
            before = (f"BEFORE ({prev.when}): {prev.summary}"
                      + (f" Notable: {'; '.join(prev.notable)}." if prev.notable else "")
                      + f" People: {prev.people}.")
        heading = "unknown" if yaw is None else f"{yaw:.0f}° on the map"
        cam = cap.get("camera")
        if cam and cam != "front":
            heading += f" (the robot's {cam} camera, looking to the robot's {cam} side)"
        try:
            if sem is None:
                rep = await self._describe(image, place or "an unnamed spot", heading, before)
            else:
                async with sem:
                    rep = await self._describe(image, place or "an unnamed spot", heading, before)
        except Exception as e:
            why = "timed out" if isinstance(e, asyncio.TimeoutError) else repr(e)
            oid = s.add(**common, photo=photo, error=f"description failed: {why}",
                        prev_id=prev.id if prev else None)
            return s.get(oid)
        if prev is None:
            rep.changes = []                                         # 沒有上一張就不該有「變化」
        model = "test" if getattr(self.ctx, "scene_describer", None) else self.cfg.get("model", "deepseek")
        oid = s.add(**common, photo=photo, report=rep, prev_id=prev.id if prev else None, model=model)
        return s.get(oid)

    def _tmp(self, name: str) -> Path:
        d = project_path(self.be.cfg.get("agent_image_dir", "runs/agent_images"))
        d.mkdir(parents=True, exist_ok=True)
        return d / name

    # ── tools ────────────────────────────────────────────────────
    @tool(moving=False)
    async def remember_here(self, note: Annotated[str, Field(description=(
            "remember_here: why the operator wants this recorded, short (e.g. '桌上的紙箱'); empty if not said."))]
                            = "") -> str:
        """Take a photo of the current view, have it described (and compared with the last record from the same
        spot and direction), and store it with the time and place. Does not move."""
        o = await self.observe("manual", note=note)
        where = o.place or (f"({o.x:.2f}, {o.y:.2f})" if o.x is not None else "an unknown position")
        if not o.ok:
            raise RobotError(f"record #{o.id} at {where} was stored without a description: {o.error}")
        return f"remembered as record #{o.id}: " + _line(o, self.store, with_time=False)

    @tool(moving=False, offline=True)
    async def recall(self,
                     hours: Annotated[float, Field(description=(
                         "recall: how far back to look, in hours (這三天 = 72; 今天 = hours since midnight)."))] = 24,
                     at_place: Annotated[str, Field(description=(
                         "recall: only this named place (e.g. meeting_204); empty for all places."))] = "",
                     keyword: Annotated[str, Field(description=(
                         "recall: only records mentioning this word, in Traditional Chinese (e.g. 紙箱); empty for "
                         "all."))] = "") -> str:
        """Read stored records (manual and patrol) from the last `hours`: time, place, direction, people, what it
        looked like, anomalies, changes since the record before, and patrol runs with stops that failed. Attaches
        up to 4 of the most relevant photos to your next step. Does not move."""
        s = self.store
        now = time.time()
        since = now - max(0.1, float(hours)) * 3600
        obs = s.query(since, place=at_place, keyword=keyword)
        runs = s.runs(since)
        head = (f"now {time.strftime('%Y-%m-%d %H:%M', time.localtime(now))}; records from "
                f"{time.strftime('%m/%d %H:%M', time.localtime(since))}"
                + (f", place {at_place}" if at_place else "") + (f", keyword '{keyword}'" if keyword else ""))
        if not obs and not runs:
            return f"{head}: no records."
        by_place = Counter(o.place or "unnamed spot" for o in obs)
        out = [f"{head}: {len(obs)} records (" + ", ".join(f"{p} {n}" for p, n in by_place.items()) + ")"
               + (f"; {sum(not o.ok for o in obs)} failed" if any(not o.ok for o in obs) else "")]
        if runs:
            st = Counter(r["status"] for r in runs)
            out.append(f"patrol runs: {len(runs)} (" + ", ".join(f"{k} {v}" for k, v in st.items()) + ")")
            for r in runs:
                if r["status"] != "done" or r["note"]:
                    out.append(f"  run #{r['id']} {time.strftime('%m/%d %H:%M', time.localtime(r['started']))} "
                               f"{r['route']}: {r['status']}" + (f" — {r['note']}" if r["note"] else ""))
        shown = _pick_lines(obs)
        if len(shown) < len(obs):
            out.append(f"(showing {len(shown)} of {len(obs)}: every record with an anomaly, change or failure, "
                       f"plus the first and last of each place per day)")
        for o in shown:
            out.append("- " + _line(o, s))
        photos = _pick_photos(obs, s)
        if photos:
            self.ctx.pending_images.extend(photos)
            out.append("attached photos: " + ", ".join(f"#{o.id} ({o.when} {o.place or 'spot'})"
                                                       for o, _ in zip(_photo_obs(obs, s), photos)))
        return "\n".join(out)

    # ── 巡檢趟次（2026-12-04）：先列出有哪幾趟，再只撈指定的那幾趟，不跟別趟混在一起 ──
    @tool(moving=False, offline=True)
    async def list_patrol_runs(self, limit: Annotated[int, Field(description=(
            "list_patrol_runs: how many of the newest runs to list (default 10)."))] = 10) -> str:
        """List the stored patrol runs, newest first: run number (#id), date and which run of that day (第N次:
        the N-th run that day, counting every run, including runs that took no photos), times, route, status,
        photos per stop, how many photos show anomalies, and why stops were missed. Does not move."""
        runs = self.store.patrol_runs()
        if not runs:
            return "no patrol runs stored"
        shown = runs[:max(1, int(limit))]
        head = (f"{len(runs)} patrol runs stored" + (f"; the newest {len(shown)}" if len(shown) < len(runs) else "")
                + ", newest first:")
        return "\n".join([head] + [_run_head(r, LIST_NOTE_CHARS) for r in shown])

    @tool(moving=False, offline=True)
    async def recall_patrol(self, runs: Annotated[str, Field(description=(
            "recall_patrol: run numbers from list_patrol_runs, e.g. '5' for one run or '4,5' to compare (at most "
            "3)."))]) -> str:
        """Read the records of the given patrol run(s) only, nothing from other runs. One run: every stop and
        direction with people, what it looked like, anomalies, and changes since the photo before it. Two or
        three runs: the same stop and direction from each run listed together, to compare. Each run's missed
        stops and why are included. Attaches up to 4 photos (when comparing: the same view from two runs side
        by side). Does not move."""
        ids = _run_ids(runs)
        st = self.store
        info = {r["id"]: r for r in st.patrol_runs()}
        out = ["patrol run " + _run_head(info[i]) for i in ids]
        obs = st.run_obs(ids)
        if not obs:
            out.append("None of these runs took any photos, so there are no records to report or compare; the notes "
                       "above say why.")
            return "\n".join(out)
        empty = [i for i in ids if not any(o.run_id == i for o in obs)]
        if empty:
            out.append("took no photos: " + ", ".join(f"#{i}" for i in empty) + " (see the notes above)")
        with_photos = [i for i in ids if i not in empty]
        places: list[str] = []
        for o in obs:
            if o.place not in places:
                places.append(o.place)
        photos: list[Path] = []
        if len(with_photos) == 1:                                    # 一趟：每站、每個方向
            for place in places:
                out.append(f"{place or 'unnamed spot'}:")
                for o in (o for o in obs if o.place == place):
                    face = f"facing {o.heading_deg:.0f}°" if o.heading_deg is not None else "direction unknown"
                    out.append(f"  {face} {o.when}: " + _view(o, st))
            photos = _pick_photos(obs, st)
        else:                                                        # 幾趟比較：同一站、同一個方向放在一起
            shown = {o.id for o in obs}
            pairs: list[tuple[int, Obs, Obs]] = []                   # (優先順序, 最早那趟, 最晚那趟)
            for place in places:
                out.append(f"{place or 'unnamed spot'}:")
                here = [o for o in obs if o.place == place]
                for i in with_photos:
                    if not any(o.run_id == i for o in here):
                        out.append(f"  #{i}: no photos at this stop")
                for c in _views(here, st.match_heading_deg):
                    face = f"facing ~{c['heading']:.0f}°" if c["heading"] is not None else "direction unknown"
                    out.append(f"  {face}:")
                    for i in with_photos:
                        o = c["by_run"].get(i)
                        if o is None:
                            if any(x.run_id == i for x in here):
                                out.append(f"    #{i}: no photo of this view")
                            continue
                        out.append(f"    #{i} {o.when}: " + _view(o, st, compare=shown))
                    ok = [c["by_run"][i] for i in with_photos if i in c["by_run"] and c["by_run"][i].ok
                          and c["by_run"][i].photo and (st.root / c["by_run"][i].photo).exists()]
                    if len(ok) >= 2:
                        rank = 0 if any(o.anomalies for o in ok) else 1 if any(o.changes for o in ok[1:]) else 2
                        pairs.append((rank, ok[0], ok[-1]))
            used_places: set[str] = set()
            for rank, a, b in sorted(pairs, key=lambda x: x[0]):
                if len(photos) >= MAX_PHOTOS:
                    break
                if rank == 2 and a.place in used_places:             # 沒異常、沒變化的：每站一組就好
                    continue
                used_places.add(a.place)
                photos.append(side_by_side(st.abs_photo(a), st.abs_photo(b), self._tmp(f"patrol_{a.id}_vs_{b.id}.jpg"),
                                           f"#{a.run_id} {a.when}", f"#{b.run_id} {b.when}"))
        if photos:
            self.ctx.pending_images.extend(photos)
            out.append(f"attached {len(photos)} photo(s)" + (" (each: the same view, earlier run left, later run "
                                                             "right)" if len(with_photos) > 1 else ""))
        return "\n".join(out)

    def check_recall_patrol(self, args: dict, turn: Turn) -> str | None:
        ids = _run_ids(args.get("runs", ""))
        if not ids:
            return "runs must be run numbers from list_patrol_runs, e.g. '5' or '4,5'"
        if len(ids) > MAX_COMPARE_RUNS:
            return f"at most {MAX_COMPARE_RUNS} runs at once"
        known = {r["id"] for r in self.store.patrol_runs()}
        missing = [i for i in ids if i not in known]
        if missing:
            return (f"no patrol run {', '.join(f'#{i}' for i in missing)}; stored runs: "
                    + (", ".join(f"#{i}" for i in sorted(known)) or "none") + " (see list_patrol_runs)")
        return None


def _run_ids(text) -> list[int]:
    """'4,5'、'#4 #5'、'4 和 5' → [4, 5]（不重複，照編號排：比較時早的那趟在前）。"""
    out: list[int] = []
    for m in re.findall(r"\d+", str(text or "")):
        if int(m) not in out:
            out.append(int(m))
    return sorted(out)


def _run_head(r: dict, note_chars: int | None = None) -> str:
    """一趟巡檢的一行：#5 12/04 第5次 10:15–10:18 inspection done: 11 photos (…), 1 with anomalies; notes: …"""
    t0 = time.localtime(r["started"])
    end = time.strftime("%H:%M", time.localtime(r["ended"])) if r["ended"] else "(still running)"
    if r["photos"]:
        what = f"{r['photos']} photos (" + ", ".join(f"{p} {n}" for p, n in r["by_place"].items()) + ")"
        if r["described"] < r["photos"]:
            what += f", {r['photos'] - r['described']} without a description"
        if r["anomaly_photos"]:
            what += f", {r['anomaly_photos']} with anomalies"
    else:
        what = "0 photos"
    note = r["note"] or ""
    if note_chars and len(note) > note_chars:
        note = note[:note_chars] + "…"
    return (f"#{r['id']} {time.strftime('%m/%d', t0)} 第{r['day_no']}次 {time.strftime('%H:%M', t0)}–{end} "
            f"{r['route']} {r['status']}: {what}" + (f"; notes: {note}" if note else ""))


def _view(o: Obs, s: MemoryStore, compare: set[int] | None = None) -> str:
    """recall_patrol 的一張照片。changes（存的時候 VLM 跟上一張同地點同方向的照片比過）：一趟時都給，並說
    比的是哪一張；幾趟比較時只在比的那張也在這次撈的範圍內才給（不然比的是別趟，會混淆）。"""
    if not o.ok:
        return f"NOT recorded — {o.error}"
    parts = [f"people {o.people}", o.summary]
    if o.image_ok is False:
        parts.append("photo unclear")
    if o.notable:
        parts.append("notable: " + "; ".join(o.notable))
    if o.anomalies:
        parts.append("ANOMALIES: " + "; ".join(o.anomalies))
    if o.prev_id and (compare is None or o.prev_id in compare):
        prev = s.get(o.prev_id)
        src = "" if prev is None else f" (run #{prev.run_id})" if prev.run_id else " (manual record)"
        parts.append(f"changes since {prev.when if prev else 'an earlier photo'}{src}: "
                     + ("; ".join(o.changes) if o.changes else "none"))
    return " | ".join(parts)


def _views(obs: list[Obs], match_deg: float) -> list[dict]:
    """同一站、幾趟的照片照方向分組（朝向差 match_deg 以內算同一個方向，每趟一組最多一張）。
    照拍攝順序（最早那趟先），所以順序跟巡檢時轉的方向一樣。"""
    groups: list[dict] = []
    for o in obs:
        best = None
        if o.heading_deg is not None:
            for g in groups:
                if g["heading"] is None or o.run_id in g["by_run"]:
                    continue
                d = heading_diff(g["heading"], o.heading_deg)
                if d <= match_deg and (best is None or d < heading_diff(best["heading"], o.heading_deg)):
                    best = g
        if best is None:
            best = {"heading": o.heading_deg, "by_run": {}}
            groups.append(best)
        best["by_run"][o.run_id] = o
    return groups


def _line(o: Obs, s: MemoryStore, with_time: bool = True) -> str:
    where = o.place or (f"spot ({o.x:.1f}, {o.y:.1f})" if o.x is not None else "unknown spot")
    head = (f"{o.when} " if with_time else "") + where + (f" facing {o.heading_deg:.0f}°" if o.heading_deg is not None
                                                          else "")
    tag = f" [patrol #{o.run_id}]" if o.run_id else ""
    if not o.ok:
        return f"{head}{tag}: NOT recorded — {o.error}"
    parts = [f"people {o.people}", o.summary]
    if o.image_ok is False:
        parts.append("photo unclear")
    if o.notable:
        parts.append("notable: " + "; ".join(o.notable))
    if o.anomalies:
        parts.append("ANOMALIES: " + "; ".join(o.anomalies))
    if o.prev_id:
        prev = s.get(o.prev_id)
        since = f" since {prev.when}" if prev else ""
        parts.append(f"changes{since}: " + ("; ".join(o.changes) if o.changes else "none"))
    if o.note:
        parts.append(f"note: {o.note}")
    return f"{head}{tag}: " + " | ".join(parts)


def _pick_lines(obs: list[Obs]) -> list[Obs]:
    if len(obs) <= MAX_LINES:
        return obs
    keep = {o.id for o in obs if o.anomalies or o.changes or not o.ok}
    first: dict = {}
    last: dict = {}
    for o in obs:
        k = (o.place, time.strftime("%Y%m%d", time.localtime(o.t)))
        first.setdefault(k, o.id)
        last[k] = o.id
    keep |= set(first.values()) | set(last.values())
    out = [o for o in obs if o.id in keep]
    return out[-MAX_LINES:]


def _photo_obs(obs: list[Obs], s: MemoryStore) -> list[Obs]:
    """附哪幾張：有異常的（新的先），再來每個地點最新的一張。"""
    have = [o for o in obs if o.ok and o.photo and (s.root / o.photo).exists()]
    picked: list[Obs] = [o for o in reversed(have) if o.anomalies][:MAX_PHOTOS]
    seen_places = {o.place for o in picked}
    for o in reversed(have):
        if len(picked) >= MAX_PHOTOS:
            break
        if o.place not in seen_places and o not in picked:
            picked.append(o)
            seen_places.add(o.place)
    return picked


def _pick_photos(obs: list[Obs], s: MemoryStore) -> list[Path]:
    return [s.abs_photo(o) for o in _photo_obs(obs, s)]

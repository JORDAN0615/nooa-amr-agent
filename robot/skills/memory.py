"""記憶 skill：拍照請 VLM 描述後存起來（remember_here），之後依時間、地點、關鍵字撈出來整理（recall）。
資料庫和 VLM 描述在 robot/memory.py；巡檢（之後的階段）也會用這裡的 observe()。"""
from __future__ import annotations

import asyncio
import time
from collections import Counter
from pathlib import Path
from typing import Annotated

from PIL import Image as PILImage
from pydantic import Field

from nooa import Image

from robot.backend import RobotError
from robot.memory import MemoryStore, Obs, SceneDescriber, SceneReport, side_by_side
from robot.model_call import model_call
from robot.skills.base import RobotSkill, tool

MAX_LINES = 200          # recall 一次最多列幾筆（三天巡檢約 3 站 × 4 面 × 8 次 × 3 天 = 288）
MAX_PHOTOS = 4           # recall 附給規劃模型看的照片


class Memory(RobotSkill):
    """Remember what the robot sees, and answer questions about the past from those records.

    - 記一下 / 拍照存起來 / 記錄這裡現在的狀況 → `remember_here`: one photo of the current view, described and
      stored with the time and place. It does not move. Put why the operator wants it in `note` (short).
    - Questions about the past (之前 / 這幾天 / 昨天 / 上次 / 巡檢紀錄 / 204 早上有人嗎 / 有沒有異常) → `recall`
      with `hours` covering the period (這三天 = 72, 今天 = hours since midnight, 這週 = 168), `at_place` for
      one place, `keyword` (Traditional Chinese, e.g. 紙箱, 門) for one thing. Then `finish` with an organized
      summary in the operator's language: per place, what it looked like and what changed over time, every
      anomaly with its time, and patrol stops that were missed and why. Use only what `recall` returned; if
      there are no records, say so. Do not call `recall` again for the same question.
    - The photos of the most relevant records are attached to your next step; mention what they show only if it
      helps.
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

    async def capture(self, source: str, note: str = "", run_id: int | None = None,
                      place: str | None = None) -> dict:
        """只拍照（車子要停在那個方向的時候）；描述可以之後再做（巡檢時邊開往下一站邊描述）。"""
        st = self.ctx.state()
        t = time.time()
        place = st.get("place") or "" if place is None else place
        x, y, yaw = st.get("x"), st.get("y"), st.get("yaw_deg")
        common = dict(t=t, source=source, place=place, x=x, y=y, heading_deg=yaw, run_id=run_id, note=note)
        s = self.store
        photo = s.photo_path(t, place, yaw)
        err = None
        for _ in range(2):                                           # 傳輸中斷的壞照片：重拍一次
            try:
                await self.be.snapshot(photo)
                with PILImage.open(photo) as im:
                    im.load()
                err = None
                break
            except Exception as e:
                err = e
        return {"common": common, "photo": photo, "error": None if err is None else f"photo failed: {err}"}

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
        d = Path(self.be.cfg.get("agent_image_dir", "runs/agent_images"))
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

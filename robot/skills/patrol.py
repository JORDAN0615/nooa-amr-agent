"""巡檢 skill：照 perceptor.yaml 的 patrols 固定路線，每站原地轉幾個方向各拍一張、請 VLM 描述存進記憶，最後回家。

路線由程式依序跑，不讓規劃模型每一步自己決定（固定流程比較可靠、比較快、不花 token）。
  - 開到一站 → 等 settle_s → 拍第 1 張 → 左轉 360/views 度 → 拍第 2 張 …（描述在背景做，車子先開往下一站）
  - 某一站到不了（規劃不出路、被擋住、逾時）：記下原因，跳過，繼續下一站
  - E-STOP、定位壞掉：整趟中止，停在原地，不硬開回家
  - 操作員說「停」：中止（Nav2 目標取消），已拍的照片照樣描述存起來
  - 一趟一筆 patrol_runs（done / partial / aborted），每張照片一筆 observation（robot/memory.py）
排程（每 3 小時、上班時間）用 schedule skill 設：prompt「執行巡檢 inspection」。
"""
from __future__ import annotations

import asyncio
import time
from typing import Annotated

from pydantic import Field

from robot.backend import RobotError
from robot.skills.base import RobotSkill, Turn, tool

BACKGROUND: set[asyncio.Future] = set()       # 巡檢被停掉後還在描述的照片


class Patrol(RobotSkill):
    """Inspection patrols: drive a fixed route, photograph every stop in several directions, return home.

    - 巡檢 / 執行巡檢 <route> / 去巡一圈 / patrol → `patrol` with the route name (default inspection). It drives
      to every stop, turns in place to photograph each direction, has the photos described and stored in
      memory, and drives back. It handles failures itself (a stop it cannot reach is recorded and skipped), so
      do not drive, turn, look or remember before or after it.
    - When it returns, `finish` with its summary in the operator's language: stops done and missed (and why),
      people seen, anomalies, changes since last time.
    - Past patrol results (巡檢報告, 第幾次, comparing runs): `list_patrol_runs` then `recall_patrol` (memory).
    """

    name = "patrol"
    title = "Inspection patrol"

    @tool(moving=True)
    async def patrol(self, route: Annotated[str, Field(description=(
            "patrol: the route name from the robot's patrol list, e.g. inspection."))] = "inspection") -> str:
        """Run the inspection patrol `route`: every stop, photos in every direction (described and stored),
        then back home. Takes several minutes."""
        pc = self.be.cfg["patrols"][route]
        stops, views, home = pc["stops"], int(pc.get("views", 4)), pc.get("return", "home")
        settle = float(pc.get("settle_s", 1.0))
        if self.ctx.dry_run:
            return await self._dry_run(route, stops, views, home)
        mem = self.ctx.skills["memory"]
        store = mem.store
        run_id = store.start_run(route)
        sem = asyncio.Semaphore(int((self.be.cfg.get("memory") or {}).get("describe_concurrency", 2)))
        pending: list[asyncio.Future] = []
        failed: list[str] = []
        notes: list[str] = []
        done: list[str] = []
        abort = None
        t0 = time.monotonic()
        try:
            for stop in stops:
                self.ctx.log(f"[patrol] {route}：開往 {stop}")
                try:
                    await self._go(stop)
                except RobotError as e:
                    failed.append(f"{stop}: {e}")
                    abort = self._abort_reason()
                    if abort:
                        break
                    continue
                for k in range(views):
                    if k:
                        try:
                            await self.ctx.tool("turn")(angle_deg=360.0 / views)
                        except RobotError as e:
                            notes.append(f"{stop}: only {k} of {views} directions (turn failed: {e})")
                            break
                    await asyncio.sleep(settle)                      # 轉完停穩再拍
                    cap = await mem.capture("patrol", run_id=run_id, place=stop)
                    pending.append(asyncio.ensure_future(mem.describe_and_store(cap, sem)))
                done.append(stop)
                abort = self._abort_reason()
                if abort:
                    break
            if abort is None and home:
                self.ctx.log(f"[patrol] {route}：回 {home}")
                try:
                    await self._go(home)
                except RobotError as e:
                    notes.append(f"return to {home} failed: {e}")
            if abort:
                notes.insert(0, f"ABORTED: {abort}")
            if pending:
                self.ctx.log(f"[patrol] {route}：等 {sum(not f.done() for f in pending)} 張照片描述完")
            # shield：等描述的時候被停，描述照樣在背景做完、存起來，不跟著被取消
            obs = await asyncio.gather(*(asyncio.shield(f) for f in pending))
        except (asyncio.CancelledError, Exception) as e:
            # 操作員說停（包括在等描述的時候）或程式出錯：這一趟一定要收尾，不能一直是 running（2026-12-07）
            why = "stopped by the operator" if isinstance(e, asyncio.CancelledError) else f"failed: {e!r}"
            store.end_run(run_id, "aborted", "; ".join([why] + failed + notes))
            for f in pending:                    # 已拍的照片照樣在背景描述、存（不等）；留著參照，免得被回收
                if not f.done():
                    BACKGROUND.add(f)
                    f.add_done_callback(BACKGROUND.discard)
            raise
        status = "aborted" if abort else "done" if len(done) == len(stops) and not failed else "partial"
        store.end_run(run_id, status, "; ".join(failed + notes))
        return self._summary(route, run_id, status, stops, done, failed, notes, obs, time.monotonic() - t0)

    async def _go(self, place: str) -> None:
        self.be.new_mission()            # 固定路線：每一段各自算導航目標上限（上限是防模型一直試探）
        await self.ctx.tool("go_to_place")(place=place)

    def _abort_reason(self) -> str | None:
        if getattr(self.be, "estopped", False):
            return "E-STOP is on"
        st = self.ctx.state()
        if st.get("localization_ok") is False:
            return f"localization is not healthy ({st.get('localization') or 'unknown'})"
        return None

    async def _dry_run(self, route, stops, views, home) -> str:
        out = []
        for stop in stops + ([home] if home else []):
            try:
                out.append(await self.ctx.tool("go_to_place")(place=stop))
            except RobotError as e:
                out.append(f"{stop}: {e}")
        return (f"[dry-run] patrol {route}: would visit {', '.join(stops)} ({views} photos each, turning "
                f"{360 / views:.0f}° between them) and return to {home}. Checks: " + " | ".join(out))

    @staticmethod
    def _summary(route, run_id, status, stops, done, failed, notes, obs, secs) -> str:
        lines = [f"patrol {route} (run #{run_id}) {status} in {secs / 60:.1f} min: "
                 f"{len(done)}/{len(stops)} stops, {sum(o.ok for o in obs)}/{len(obs)} photos described"]
        for stop in stops:
            mine = [o for o in obs if o.place == stop]
            if not mine:
                why = next((f.split(': ', 1)[1] for f in failed if f.startswith(stop + ':')), "not reached")
                lines.append(f"- {stop}: MISSED — {why}")
                continue
            ok = [o for o in mine if o.ok]
            ppl = [o.people for o in ok if o.people is not None]
            parts = [f"{len(mine)} photos", f"people {max(ppl) if ppl else '?'}"]
            an = sorted({a for o in ok for a in o.anomalies})
            ch = sorted({c for o in ok for c in o.changes})
            parts.append("ANOMALIES: " + "; ".join(an) if an else "no anomalies")
            if any(o.prev_id for o in ok):
                parts.append("changes: " + ("; ".join(ch) if ch else "none"))
            bad = [o for o in mine if not o.ok]
            if bad:
                parts.append(f"{len(bad)} not described ({bad[0].error})")
            if ok:
                parts.append(ok[0].summary)
            lines.append(f"- {stop}: " + " | ".join(parts))
        lines += [f"- note: {n}" for n in notes]
        return "\n".join(lines)

    def check_patrol(self, args: dict, turn: Turn) -> str | None:
        routes = self.be.cfg.get("patrols") or {}
        r = args.get("route") or "inspection"
        if r not in routes:
            return f"unknown patrol route {r!r}; routes: {list(routes)}"
        bad = [p for p in routes[r]["stops"] + [routes[r].get("return", "home")] if p and p not in self.be.places]
        if bad:
            return f"patrol {r} has stops that are not places: {bad}"
        return None

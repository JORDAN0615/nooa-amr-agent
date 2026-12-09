"""定位 skill：查位置、重新定位。重新定位交給修復 agent（robot/recovery_agent.py，另一個有自己 tools 的 agent）。"""
from __future__ import annotations

import json
from pathlib import Path

from robot.backend import RobotError
from robot.skills.base import RobotSkill, Turn, tool


class Localization(RobotSkill):
    """Know where the robot is, and fix its localization.

    - Driving tools already try re-localization once by themselves when localization breaks.
    - If localization is broken and re-localization failed, stop and ask a person.
    """

    name = "localization"
    title = "Localization"

    @tool(moving=False)
    async def where_am_i(self) -> str:
        """Current position and localization health."""
        return json.dumps(self.ctx.state(), ensure_ascii=False)

    @tool(moving=False)
    async def check_localization_alignment(self) -> str:
        """Read-only geometric check of whether the robot's current map pose matches the static map walls,
        using one live nvblox occupancy snapshot. Does NOT move the robot, trigger cuVGL, or modify the pose.
        Use when the operator asks to verify/check if localization has drifted or is aligned with the map;
        attaches a side-by-side wall overlay image for visual inspection."""
        chk = await self.be.check_wall_alignment()
        if chk.overlay_path:
            self.ctx.pending_images.append(Path(chk.overlay_path))
        payload = {
            "verdict": chk.verdict,
            "summary": chk.summary,
            "reported": chk.reported.model_dump(),
            "best_local": chk.best_local.model_dump(),
            "drift_m": chk.drift_m,
            "drift_deg": chk.drift_deg,
            "overlay_path": chk.overlay_path,
            "pose_modified": False,
        }
        return json.dumps(payload, ensure_ascii=False)

    @tool(moving=True)
    async def relocalize(self) -> str:
        """Fix the robot's localization while keeping the robot stationary (runs wall_match pre-check,
        single-shot cuVGL, head-to-head wall-alignment judge, and post-apply wall verification; never turns
        or shifts blindly). Use when the operator asks to re-localize / says the robot is lost or its
        position is wrong, or when robot.localization_ok is false and the request needs look_for. If it
        fails, do not call it again for this request; ask the operator."""
        h = self.be.localization_health()
        if self.ctx.dry_run:
            return (f"[dry-run] would re-localize stationary via wall_match + cuVGL "
                    f"(localization now: {h.get('why')})")
        problem = (h.get("why", "") if not h.get("ok") or h.get("wheel_only")
                   else "the operator says the position is wrong")
        r = await self.ctx.recover(problem)
        tried = "; ".join(f"{st['skill']} {st.get('args') or ''} → {st['outcome']}" for st in r.scan)
        if not r.accepted:
            cands = {k: str(v) for k, v in r.candidates.items()}
            raise RobotError(f"Re-localization did not succeed: {r.reason}. Tried: {tried}. Candidates: {cands}. "
                             "The robot is stopped; a person must re-localize it.")
        loc = self.be.localization()
        return (f"re-localized at ({loc['x']}, {loc['y']}, {loc['yaw_deg']}°); "
                f"localization now: {self.be.localization_health().get('why')}. Tried: {tried}")

    def check_relocalize(self, args: dict, turn: Turn) -> str | None:
        h = turn.history
        if any(s.skill == "relocalize" and not s.ok and not s.result.startswith("REJECTED") for s in h):
            return "relocalize already failed for this request; a person must help (use ask_operator)"
        lh = self.be.localization_health()
        if any(s.skill == "relocalize" and s.ok for s in h) and lh.get("ok") and not lh.get("wheel_only"):
            return "localization was already fixed and is healthy now"
        if self.ctx.recoveries >= self.ctx.max_recoveries:
            return (f"re-localization was already tried {self.ctx.recoveries} times for this request; "
                    "ask the operator")
        return None

"""排程 skill：用對話設定「什麼時候自動執行哪一句指令」（cron）。觸發在 UI server（robot/scheduler.py）。"""
from __future__ import annotations

import time
from typing import Annotated

from pydantic import Field

from robot.backend import RobotError
from robot.scheduler import NAME_RE, Cron, CronError, ScheduleStore, fmt
from robot.skills.base import RobotSkill, Turn, tool

JOB = Field(description="the schedule's short name, letters / digits / _ / - or Chinese, e.g. inspection.")


class Schedule(RobotSkill):
    """Run a request automatically at set times (like cron), e.g. a patrol every 3 hours.

    - 每 X 小時 / 每天幾點 / 上班時間 / 定期 + a request → `schedule_task` with a short `job` name, a 5-field
      `cron` in local time and `prompt` = the request to run, written the way the operator would say it
      (e.g. 執行巡檢 inspection). cron = minute hour day month weekday; weekday 0 = Sunday, 1-5 = Mon-Fri.
      Examples: every 3 h from 9:00 to 18:00 on weekdays = `0 9-18/3 * * 1-5` (9:00, 12:00, 15:00, 18:00);
      every day at 17:30 = `30 17 * * *`; Mondays at 9:00 = `0 9 * * 1`.
    - If the operator did not say clearly when (e.g. 定期巡檢, 每天 with no time), `ask_operator` first.
    - After saving, `finish` with the next run times the tool returned, so the operator can check them.
    - The same `job` name again replaces that schedule (change time or request).
    - 有哪些排程 / 排程跑得怎樣 / 為什麼沒跑 → `list_schedules`. 暫停 / 恢復 / 刪掉排程 → `pause_schedule` /
      `resume_schedule` / `delete_schedule`.
    - Scheduled requests run only while the web UI server runs. When a time comes while the robot is busy with
      another request, E-STOP is on or the robot is not connected, that run is skipped and recorded (not
      queued, not made up later).
    """

    name = "schedule"
    title = "Scheduling requests"

    @property
    def store(self) -> ScheduleStore:
        s = getattr(self, "_store", None)
        if s is None:
            s = self._store = ScheduleStore.from_cfg(self.be.cfg.get("schedule"))
        return s

    @property
    def min_interval_min(self) -> float:
        return float((self.be.cfg.get("schedule") or {}).get("min_interval_min", 30))

    @tool(moving=False, offline=True)
    async def schedule_task(self, job: Annotated[str, JOB],
                            cron: Annotated[str, Field(description=(
                                "schedule_task: 5-field cron in local time: minute hour day month weekday "
                                "(e.g. '0 9-18/3 * * 1-5')."))],
                            prompt: Annotated[str, Field(description=(
                                "schedule_task: the request to run at those times, as the operator would say "
                                "it (e.g. '執行巡檢 inspection')."))]) -> str:
        """Save a schedule (or replace the one with the same name). Returns the next run times. Does not move
        now; the request runs later at those times."""
        j, new = self.store.upsert(job.strip(), cron.strip(), prompt.strip())
        nxt = Cron(j.cron).next_times(time.time(), 3)
        return (f"{'saved new' if new else 'updated'} schedule '{j.name}': cron '{j.cron}', request "
                f"'{j.prompt}'; next runs: {', '.join(fmt(t) for t in nxt)}" + self._offline_note())

    def check_schedule_task(self, args: dict, turn: Turn) -> str | None:
        job, cron, prompt = (args.get(k, "").strip() for k in ("job", "cron", "prompt"))
        if not NAME_RE.match(job):
            return "job must be 1-40 letters, digits, _ or - (Chinese is fine), no spaces"
        try:
            c = Cron(cron)
        except CronError as e:
            return f"bad cron: {e}"
        if not c.next_times(time.time(), 1):
            return f"cron '{cron}' never runs (e.g. 31 February)"
        gap = c.min_gap_min(time.time())
        if gap is not None and gap < self.min_interval_min:
            return (f"cron '{cron}' runs every {gap:.0f} min; schedules may run at most every "
                    f"{self.min_interval_min:.0f} min")
        if not prompt or len(prompt) > 300:
            return "prompt must be 1-300 characters"
        return None

    @tool(moving=False, offline=True)
    async def list_schedules(self) -> str:
        """All schedules with their times, request, next run, and the results of their last runs (done,
        skipped and why, failed)."""
        jobs = self.store.jobs()
        if not jobs:
            return "no schedules"
        out = []
        for j in jobs:
            nxt = Cron(j.cron).next_after(time.time()) if j.enabled else None
            out.append(f"'{j.name}': cron '{j.cron}', request '{j.prompt}', "
                       + (f"next {fmt(nxt)}" if nxt else "PAUSED" if not j.enabled else "never runs"))
            for r in self.store.runs(j.name, 3):
                out.append(f"  {fmt(r['due'])}: {r['status']}" + (f" — {r['message'][:160]}" if r["message"] else ""))
        return "\n".join(out)

    def _offline_note(self) -> str:
        """車子沒連上時建立／恢復排程：提醒到點時還沒連上會跳過（不要讓操作員以為排好就一定會跑）。"""
        if self.ctx.connected:
            return ""
        return (". NOTE: the robot is not connected right now; if it is still not connected at a run time, that "
                "run is skipped (tell the operator).")

    def _need(self, job: str):
        j = self.store.get(job)
        if j is None:
            names = [x.name for x in self.store.jobs()]
            raise RobotError(f"no schedule named '{job}' (schedules: {names or 'none'})")
        return j

    @tool(moving=False, offline=True)
    async def pause_schedule(self, job: Annotated[str, JOB]) -> str:
        """Stop a schedule from running until resumed (it is kept)."""
        self._need(job)
        self.store.set_enabled(job, False)
        return f"schedule '{job}' paused"

    @tool(moving=False, offline=True)
    async def resume_schedule(self, job: Annotated[str, JOB]) -> str:
        """Let a paused schedule run again. Returns the next run time."""
        j = self._need(job)
        self.store.set_enabled(job, True)
        nxt = Cron(j.cron).next_after(time.time())
        return f"schedule '{job}' resumed; next run {fmt(nxt) if nxt else 'never'}" + self._offline_note()

    @tool(moving=False, offline=True)
    async def delete_schedule(self, job: Annotated[str, JOB]) -> str:
        """Delete a schedule (its past run records stay)."""
        self._need(job)
        self.store.delete(job)
        return f"schedule '{job}' deleted"

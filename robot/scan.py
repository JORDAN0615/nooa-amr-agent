"""擺頭重新定位：原地朝向 cuVGL 配對不到時，決定「下一步往哪轉、轉多少」。

兩個策略介面相同，由 perceptor.yaml 的 relocalization.scan.strategy 切換：
  FixedScan  固定順序（預設 左 45° → 右 90° → 左 45°），不用模型
  VlmScan    模型看前鏡頭畫面，選特徵比較多的方向（NOOA Predict，一次回答、不碰機器人）

分工（NOOA：模型提出，確定性程式驗證）：
  策略只回答「往哪轉、轉多少」。要不要擺頭、轉完要停多久、什麼時候觸發 cuVGL、結果能不能用，
  全部由 localization.scan_for_match 和 RelocalizationPolicy 決定；碰撞由 Nav2 /spin 檢查。
  VlmScan 的答案會先被 validate() 檢查：角度必須在允許清單、不能轉回試過或被擋的朝向、
  不能超過累計上限。不合格就改用固定順序的下一步，並記錄原因。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from nooa import Agent, Image, strategy
from nooa.strategies import PredictStrategy

from robot.backend import RobotError
from robot.paths import project_path


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class ScanContext(BaseModel):
    """目前的擺頭狀態。所有朝向都是「相對於開始擺頭時」的角度（度，正值向左）。"""
    heading_deg: float = 0.0
    tried_deg: list[float] = Field(default_factory=lambda: [0.0])   # 觸發過 cuVGL 的朝向
    blocked_deg: list[float] = Field(default_factory=list)          # 想轉去但 /spin 被擋的朝向
    turned_total_deg: float = 0.0
    turns: int = 0


class TurnChoice(BaseModel):
    angle_deg: float               # 這次要轉的角度（正值向左）
    reason: str
    source: str                    # fixed / vlm / vlm->fixed（模型答案不合格，改用固定順序）


def _near(a: float, items: list[float], tol: float = 10.0) -> bool:
    return any(abs(_wrap(a - b)) <= tol for b in items)


# ── 固定順序 ─────────────────────────────────────────────────────
class FixedScan:
    name = "fixed"

    def __init__(self, cfg: dict):
        # pattern 是一步一步的相對轉角；換成「要去的朝向」，被擋時才能直接跳到下一個朝向
        heads, h = [], 0.0
        for a in cfg["pattern_deg"]:
            h += a
            if not _near(h, [0.0]) and not _near(h, heads):
                heads.append(h)
        self.headings = heads
        self.lim = cfg.get("max_abs_deg", 90)

    async def next_turn(self, ctx: ScanContext, backend=None) -> TurnChoice | None:
        for target in self.headings:
            if _near(target, ctx.tried_deg) or _near(target, ctx.blocked_deg):
                continue
            angle = _wrap(target - ctx.heading_deg)
            if abs(angle) > self.lim:
                angle = self.lim if angle > 0 else -self.lim
            return TurnChoice(angle_deg=angle, reason=f"fixed pattern: heading {target:+.0f}°", source="fixed")
        return None


# ── 模型選方向 ───────────────────────────────────────────────────
class ScanAdvice(BaseModel):
    direction: Literal["left", "right", "stop"]
    angle_deg: int = Field(description="One of the allowed angles. Ignored when direction is stop.")
    reason: str = Field(description="What you see that makes this direction better, in one sentence.")


class ScanAdvisor(Agent):
    """You help a warehouse robot re-localize. Its visual localizer matches camera images against a
    map of visual features recorded earlier. Matching works on distinctive, static, textured things
    (shelves, racks, desks, posters, doorways, machines) and fails on blank walls, glass, large plain
    cardboard boxes close to the camera, people, or dark/over-exposed views."""

    @strategy(PredictStrategy())
    async def choose(self, image: Image, allowed_angles_deg: list[int], tried_relative_deg: list[float],
                     blocked_relative_deg: list[float], turned_total_deg: float,
                     max_total_deg: float) -> ScanAdvice:
        """`image` is the robot's forward camera right now; localization just failed with this view.
        Decide which way the robot should turn in place to see more distinctive static features.
        Left of the image is the robot's left. Headings are relative to where scanning started
        (positive = left). `tried_relative_deg` already failed; `blocked_relative_deg` would collide.
        Pick an angle from `allowed_angles_deg` that leads to a heading not tried or blocked.
        Return direction "stop" if every reasonable heading has been tried, or turning further would
        exceed `max_total_deg` in total. Judge only from what is visible; do not invent objects."""
        ...


class VlmScan:
    name = "vlm"

    def __init__(self, cfg: dict, llm, fallback: FixedScan | None = None):
        self.cfg = cfg
        self.llm = llm
        self.fallback = fallback or FixedScan(cfg)
        self.angles = [int(a) for a in cfg["vlm_angles_deg"]]
        self.image_dir = project_path(cfg.get("image_dir", "runs/scan_images"))
        self.last_image: Path | None = None
        self.last_advice: ScanAdvice | None = None

    async def advise(self, ctx: ScanContext, backend) -> ScanAdvice:
        path = self.image_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_turn{ctx.turns}.jpg"
        self.last_image = await backend.snapshot(path)
        advice = await ScanAdvisor(llm=self.llm).choose(
            Image.from_file(str(self.last_image)), self.angles,
            [round(t, 1) for t in ctx.tried_deg], [round(b, 1) for b in ctx.blocked_deg],
            round(ctx.turned_total_deg, 1), float(self.cfg["max_total_deg"]))
        self.last_advice = advice
        return advice

    def validate(self, a: ScanAdvice, ctx: ScanContext) -> str | None:
        """模型的答案能不能用？不能用時回傳原因。"""
        if a.direction == "stop":
            return None
        if a.angle_deg not in self.angles:
            return f"angle {a.angle_deg}° not in {self.angles}"
        angle = a.angle_deg if a.direction == "left" else -a.angle_deg
        target = ctx.heading_deg + angle
        if _near(target, ctx.tried_deg):
            return f"heading {target:+.0f}° was already tried"
        if _near(target, ctx.blocked_deg):
            return f"heading {target:+.0f}° is blocked"
        if ctx.turned_total_deg + abs(angle) > self.cfg["max_total_deg"]:
            return f"would exceed {self.cfg['max_total_deg']}° of total turning"
        return None

    async def next_turn(self, ctx: ScanContext, backend) -> TurnChoice | None:
        try:
            a = await self.advise(ctx, backend)
        except (RobotError, Exception) as e:          # 沒畫面或模型掛掉：不能卡住重新定位
            fb = await self.fallback.next_turn(ctx, backend)
            if fb:
                fb.source, fb.reason = "vlm->fixed", f"model unavailable ({e!r}); {fb.reason}"
            return fb
        why = self.validate(a, ctx)
        if why is None:
            if a.direction == "stop":
                return None
            angle = a.angle_deg if a.direction == "left" else -a.angle_deg
            return TurnChoice(angle_deg=angle, reason=a.reason, source="vlm")
        fb = await self.fallback.next_turn(ctx, backend)
        if fb:
            fb.source, fb.reason = "vlm->fixed", f"model answer rejected ({why}); {fb.reason}"
        return fb


def make_scan_strategy(cfg: dict, llm=None, log=print):
    """依設定建立擺頭策略；回傳 (strategy, shadow)。shadow 只記錄模型會怎麼選，不影響動作。"""
    sc = cfg.get("scan", {})
    if not sc.get("enabled"):
        return None, None
    fixed = FixedScan(sc)
    if sc.get("strategy") == "vlm":
        if llm is None:
            log("[scan] strategy=vlm 但沒有 LLM，改用固定順序")
            return fixed, None
        return VlmScan(sc, llm, fixed), None
    shadow = VlmScan(sc, llm, fixed) if sc.get("shadow_vlm") and llm is not None else None
    return fixed, shadow

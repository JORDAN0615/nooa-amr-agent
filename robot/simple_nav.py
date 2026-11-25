"""最基本的版本：下 prompt → LLM 規劃要去哪些點 → 直接發給 Perceptor 開始走（不用人確認）。

    uv run python -m robot.simple_nav "去 shelf B，再回 dock"
    uv run python -m robot.simple_nav --url ws://127.0.0.1:9090 "去 shelf B"   # 本機假 Perceptor

分工：
  LLM（NavPlanner.plan）只做一件事：把一句話變成「依序要去的點」。它不呼叫任何工具，
    也碰不到機器人；地點和座標用「參數」直接給它看。
  orchestration（go 函式，一般 Python）：確認感知 → 叫 LLM 規劃 → 逐步發目標 → 有錯就停。
  Ros2Backend：驗證並發座標給 Perceptor，等它回報到達或失敗。
"""
from __future__ import annotations

import asyncio
import os
import sys

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")  # dummy: 172.17.5.206:8080 has no auth

from pydantic import BaseModel

from nooa import Agent, strategy
from nooa.strategies import PredictStrategy
from nooa.unifiedllm import get_llm_client

from robot.backend import RobotError
from robot.ros2_backend import Ros2Backend


# ── LLM 要交出來的東西（型別 = 規格，格式不對 NOOA 會自動重試）──────────
class Step(BaseModel):
    place: str | None = None      # 有名字的地點（優先用這個）
    x: float | None = None        # 只有使用者明確給座標時才填
    y: float | None = None
    yaw_deg: float | None = None


class Plan(BaseModel):
    steps: list[Step]             # 依序要去的點；做不到就給空清單
    reason: str                   # 為什麼這樣規劃，或為什麼做不到


# ── System 2：LLM 規劃（Predict：一次回答，不寫程式、不用工具）────────────
class NavPlanner(Agent):
    """You turn an operator's request into an ordered list of navigation goals for a mobile robot."""

    @strategy(PredictStrategy())
    async def plan(self, request: str, places: dict[str, dict]) -> Plan:
        """Plan the goals for the request.
        `places` maps each known place name to its map pose (x, y in meters, yaw in degrees)
        and a `desc` of what is there. Match the request to a place only when its desc clearly
        names the same location; similar-sounding is not enough.
        Use x, y, yaw_deg only when the operator gives explicit coordinates (yaw 0 = +x / east,
        counter-clockwise positive; default 0 if not given).
        If the request mentions a place that is not in `places`, return no steps and say why."""
        ...


# ── orchestration：固定流程，一般 Python ──────────────────────────────
async def go(request: str, url: str | None = None) -> None:
    llm = get_llm_client("deepseek")
    try:
        async with Ros2Backend(url=url) as robot:
            await asyncio.sleep(0.3)                      # 等第一批 topic

            # 1. 確認感知正常（固定步驟，不交給 LLM）
            await robot.start_cuvslam()
            await robot.start_nvblox()

            # 2. LLM 規劃：地點表當參數給它
            plan = await NavPlanner(llm=llm).plan(request, robot.places)
            print("計畫：", [s.model_dump(exclude_none=True) for s in plan.steps])
            print("理由：", plan.reason)
            if not plan.steps:
                print("沒有可執行的步驟，結束。")
                return

            # 3. 逐步發給 Perceptor；任何一步失敗就停，不讓 LLM 臨場發揮
            for i, s in enumerate(plan.steps, 1):
                try:
                    if s.place:
                        await robot.navigate(s.place)
                    elif s.x is not None and s.y is not None:
                        await robot.navigate_pose(s.x, s.y, s.yaw_deg or 0.0)
                    else:
                        raise RobotError(f"Step {i} has neither a place nor x/y: {s}")
                except RobotError as e:
                    print(f"第 {i} 步失敗，停止：{e}")
                    break
                print(f"第 {i} 步完成：{robot.localization()}")

            print("後端紀錄：", robot.log)
    finally:
        await llm.aclose()


if __name__ == "__main__":
    args = sys.argv[1:]
    url = None
    if args[:1] == ["--url"]:
        url, args = args[1], args[2:]
    asyncio.run(go(" ".join(args), url))

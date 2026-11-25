"""NOOA 測試任務：三種用法各一個，跑完到 trace viewer 看過程。

執行：uv run python test_tasks.py          # 全部跑
      uv run python test_tasks.py 2        # 只跑第 2 個
"""
import asyncio
import os
import sys
from typing import Literal

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")  # dummy: 172.17.5.206:8080 has no auth

from pydantic import BaseModel

from nooa import Agent, strategy
from nooa.strategies import PredictStrategy
from nooa.unifiedllm import get_llm_client

llm = get_llm_client("deepseek")


# ── 測試 1：Predict ── 一次判斷、輸出限定選項（不寫程式、不呼叫工具）
class Router(Agent, llm=llm):
    """You route customer messages to the right team."""

    @strategy(PredictStrategy())
    async def route(self, message: str) -> Literal["sales", "support", "abuse"]:
        """Choose the team that should receive the message."""
        ...


# ── 測試 2：結構化輸出 ── 回傳 Pydantic 型別，格式不對會自動重試
class Robot(BaseModel):
    name: str
    joints: int
    sensors: list[str]
    control_hz: int


class SpecReader(Agent, llm=llm):
    """You extract structured facts from robot descriptions."""

    @strategy(PredictStrategy())
    async def extract(self, text: str) -> Robot:
        """Extract the robot's spec. Do not invent values that are not in the text."""
        ...


# ── 測試 3：CodeAct ── 模型寫 Python、呼叫你寫的方法、算出答案（預設 strategy）
class WarehouseAgent(Agent, llm=llm):
    """You manage a small warehouse. Use the available methods; never guess stock."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._stock = {"bolt": 120, "nut": 80, "gripper": 3, "camera": 5}
        self._price = {"bolt": 0.2, "nut": 0.1, "gripper": 450.0, "camera": 180.0}

    def list_items(self) -> list[str]:
        """Return all item names."""
        return list(self._stock)

    def stock_of(self, item: str) -> int:
        """Return how many units of an item are in stock."""
        return self._stock[item]

    def price_of(self, item: str) -> float:
        """Return the unit price of an item in USD."""
        return self._price[item]

    async def inventory_value(self) -> float:
        """Compute the total value of everything in stock, in USD."""
        ...


async def main(which: str | None):
    try:
        if which in (None, "1"):
            r = await Router().route("Your robot arm keeps dropping parts, please help")
            print("1. Predict 分流 ->", r)
        if which in (None, "2"):
            r = await SpecReader().extract(
                "MicroDuck is a small biped with 15 actuators. It carries a camera, "
                "a LiDAR and an IMU, and its policy loop runs at 50 Hz."
            )
            print("2. 結構化輸出 ->", r)
        if which in (None, "3"):
            r = await WarehouseAgent().inventory_value()
            print("3. CodeAct 計算 ->", r, "（正確答案 2282.0）")
    finally:
        await llm.aclose()


asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else None))

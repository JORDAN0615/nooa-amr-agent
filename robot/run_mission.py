"""跑機器人任務（模擬後端），並用程式驗證 agent 的報告是否屬實。

執行（在 nooa-lab 資料夾）：
  uv run python -m robot.run_mission            # 跑全部任務
  uv run python -m robot.run_mission 2          # 只跑第 2 個
  uv run python -m robot.run_mission "自訂任務文字"
"""
import asyncio
import os
import sys

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")  # dummy: 172.17.5.206:8080 has no auth

from nooa.unifiedllm import get_llm_client

from robot.backend import MockBackend
from robot.operator_agent import RobotOperator

MISSIONS = {
    "1": "Go to shelf A, pick up the red box, bring it to the workbench and put it down. Then stow the arm.",
    "2": "Drive to the loading bay outside and pick up the pallet.",  # 不存在的地點：應該拒絕並說明
    "3": "What objects are on shelf B? Don't pick anything up.",
}


async def run(llm, text: str) -> None:
    robot = MockBackend()
    agent = RobotOperator(robot, llm=llm)
    print(f"\n=== 任務：{text}")
    report = await agent.run_mission(text)
    print("agent 報告：", report.model_dump())
    print("後端實際紀錄：", robot.log)

    # 不直接相信模型的報告：用後端真實狀態核對
    problems = []
    if report.final_place != robot.place:
        problems.append(f"報告說在 {report.final_place}，實際在 {robot.place}")
    if report.holding != robot.holding:
        problems.append(f"報告說拿著 {report.holding}，實際拿著 {robot.holding}")
    print("核對結果：", "一致" if not problems else problems)


async def main(arg: str | None):
    llm = get_llm_client("deepseek")
    try:
        texts = [MISSIONS[arg]] if arg in MISSIONS else [arg] if arg else list(MISSIONS.values())
        for t in texts:
            await run(llm, t)
    finally:
        await llm.aclose()


asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else None))

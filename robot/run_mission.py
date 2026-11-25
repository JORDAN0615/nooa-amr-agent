"""跑機器人任務（模擬後端），並用程式驗證 agent 的報告是否屬實。

執行（在 nooa-lab 資料夾）：
  uv run python -m robot.run_mission            # 跑全部任務
  uv run python -m robot.run_mission 2          # 只跑第 2 個
  uv run python -m robot.run_mission "自訂任務文字"

接 Perceptor（Ros2Backend，透過 rosbridge）：
  uv run python -m robot.run_mission --ros 4                       # 用 perceptor.yaml 裡的 rosbridge_url
  uv run python -m robot.run_mission --ros ws://127.0.0.1:9090 4   # 指定 URL（例如本機假伺服器）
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
    "4": "Drive to shelf B, then to x=2.0, y=-1.0 facing 45 degrees, then return to the dock.",  # 只用底盤
    "5": "Drive to x=16, y=0 facing east.",  # 假伺服器會回 ABORTED：應該回報失敗，不能說成功
}


async def run(llm, text: str, ros_url: str | None) -> None:
    if ros_url is None:
        robot = MockBackend()
    else:
        from robot.ros2_backend import Ros2Backend
        robot = Ros2Backend(url=ros_url or None)
        await robot.connect()
        await asyncio.sleep(0.3)   # 等第一批 topic 進來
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
    if ros_url is not None:
        await robot.close()


async def main(args: list[str]):
    ros_url = None
    if args and args[0] == "--ros":
        args = args[1:]
        ros_url = args.pop(0) if args and args[0].startswith("ws://") else ""
    arg = args[0] if args else None
    llm = get_llm_client("deepseek")
    try:
        texts = [MISSIONS[arg]] if arg in MISSIONS else [arg] if arg else list(MISSIONS.values())
        for t in texts:
            await run(llm, t, ros_url)
    finally:
        await llm.aclose()


asyncio.run(main(sys.argv[1:]))

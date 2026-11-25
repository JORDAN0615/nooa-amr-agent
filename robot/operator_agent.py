"""RobotOperator：NOOA agent，負責「規劃與排程」，不直接控制關節或輪子。

分層：
  LLM 方法 run_mission  ──呼叫──▶  一般方法（工具）  ──呼叫──▶  self._robot（後端）
  (模型決定做什麼、什麼順序)      (固定行為、回傳清楚)          (Mock / ROS 2，安全檢查在這)

模型看得到：類別說明、下面每個工具的名稱 / 型別 / docstring。
模型看不到：self._robot（底線開頭 = 隱藏），所以它只能透過工具操作機器人。
"""
from __future__ import annotations

from pydantic import BaseModel

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.strategies import CodeActStrategy

from robot.backend import ARM_POSES, PLACES, MockBackend


class MissionReport(BaseModel):
    success: bool
    actions: list[str]          # 依序列出實際執行過的工具呼叫
    final_place: str
    holding: str | None
    notes: str                  # 失敗原因或需要人注意的事


class RobotOperator(Agent):
    """You operate a mobile manipulator (AMR base + arm) only through the methods on self.
    You plan and sequence actions; you never control wheels or joints directly.
    Check perception before moving. If a method raises an error, read the message,
    fix the precondition, and retry. If a request is impossible or unsafe, stop and
    explain why in the report instead of guessing."""

    def __init__(self, backend: MockBackend, **kwargs):
        super().__init__(**kwargs)
        self._robot = backend   # 隱藏：模型碰不到後端本身

    # ── 狀態 / 感知 ──────────────────────────────────────────────
    def known_places(self) -> list[str]:
        """Return the named places the robot is allowed to drive to."""
        return list(PLACES)

    def known_arm_poses(self) -> list[str]:
        """Return the named arm poses the arm is allowed to move to."""
        return list(ARM_POSES)

    def perception_status(self) -> dict:
        """Return whether cuVSLAM (localization) and nvblox (obstacle map) are running."""
        return {"cuvslam": self._robot.cuvslam, "nvblox": self._robot.nvblox}

    def where_am_i(self) -> dict:
        """Return the robot's localization: tracking flag, x/y in meters, and named place (None if not tracking)."""
        return self._robot.localization()

    def robot_state(self) -> dict:
        """Return arm pose and the object currently held by the gripper (None if empty)."""
        return {"arm": self._robot.arm, "holding": self._robot.holding}

    def detect_objects(self) -> list[str]:
        """Return the names of objects the camera sees at the current place."""
        return self._robot.detect()

    async def start_cuvslam(self) -> str:
        """Start cuVSLAM visual localization. Required before navigating and before nvblox."""
        await self._robot.start_cuvslam()
        return "cuVSLAM tracking"

    async def start_nvblox(self) -> str:
        """Start nvblox 3D mapping / obstacle costmap. Requires cuVSLAM. Required before navigating."""
        await self._robot.start_nvblox()
        return "nvblox running"

    # ── 動作 ────────────────────────────────────────────────────
    async def navigate_to(self, place: str) -> str:
        """Drive the base to a named place (see known_places). The arm must be stowed first."""
        await self._robot.navigate(place)
        return f"arrived at {place}"

    async def move_arm(self, pose: str) -> str:
        """Move the arm to a named pose (see known_arm_poses). Use 'stow' before driving;
        'pre_pick' -> 'pick' to reach an object; 'place' to put an object down."""
        await self._robot.arm_to(pose)
        return f"arm at {pose}"

    async def grasp(self, obj: str) -> str:
        """Close the gripper on a detected object. The arm must be at 'pick'."""
        await self._robot.grasp(obj)
        return f"holding {obj}"

    async def release(self) -> str:
        """Open the gripper to put down the held object. The arm must be at 'place'."""
        await self._robot.release()
        return "released"

    # ── LLM 方法：唯一交給模型的地方 ───────────────────────────────
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=12)))
    async def run_mission(self, request: str) -> MissionReport:
        """Carry out the operator's request with the robot and report what you actually did."""
        ...

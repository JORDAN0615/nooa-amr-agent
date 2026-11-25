"""機器人後端：唯一直接碰硬體 / ROS 2 的一層。

現在是 MockBackend（純模擬，不會動任何真機）。之後換成 Ros2Backend，
方法名稱與行為保持一樣，agent 那層完全不用改。

每個方法對應到真實系統的哪裡，寫在 docstring 的「ROS 2:」那一行。
安全檢查放在這一層：不管 LLM 怎麼呼叫，違反前提就丟 RobotError，不會執行。
"""
from __future__ import annotations

import asyncio
import math


class RobotError(RuntimeError):
    """Raised when a command is refused or fails. The message says why and how to fix it."""


# 地圖上「有名字的地點」。只允許去這些地方，不接受任意座標（相當於簡易 geofence）。
PLACES: dict[str, tuple[float, float]] = {
    "dock": (0.0, 0.0),
    "shelf_a": (4.0, 1.5),
    "shelf_b": (4.0, -1.5),
    "workbench": (1.0, 3.0),
}
# 手臂只允許去「事先教好、驗證過」的姿勢，不接受任意關節角。
ARM_POSES = ("stow", "home", "pre_pick", "pick", "place")
WORK_SURFACES = ("shelf_a", "shelf_b", "workbench")


class MockBackend:
    def __init__(self) -> None:
        self.places = {n: {"x": x, "y": y, "yaw": 0} for n, (x, y) in PLACES.items()}
        self.place = "dock"
        self.xy = PLACES["dock"]
        self.cuvslam = False
        self.nvblox = False
        self.arm = "stow"
        self.holding: str | None = None
        self.objects = {"shelf_a": ["red_box", "blue_bin"], "shelf_b": ["green_box"], "workbench": [], "dock": []}
        self.log: list[str] = []

    # ── 感知 / 定位 ──────────────────────────────────────────────
    async def start_cuvslam(self) -> None:
        """ROS 2: launch isaac_ros_visual_slam; wait until /visual_slam/status reports tracking."""
        await asyncio.sleep(0.2)
        self.cuvslam = True
        self.log.append("start cuVSLAM")

    async def start_nvblox(self) -> None:
        """ROS 2: launch nvblox; it consumes cuVSLAM pose + depth and publishes the costmap layer."""
        if not self.cuvslam:
            raise RobotError("nvblox needs a pose from cuVSLAM. Start cuVSLAM first.")
        await asyncio.sleep(0.2)
        self.nvblox = True
        self.log.append("start nvblox")

    def localization(self) -> dict:
        """ROS 2: latest /visual_slam/tracking/odometry + status."""
        return {"tracking": self.cuvslam, "x": self.xy[0], "y": self.xy[1], "place": self.place if self.cuvslam else None}

    def detect(self) -> list[str]:
        """ROS 2: latest detections from the object detection node (e.g. isaac_ros_rtdetr / yolo)."""
        return list(self.objects.get(self.place, []))

    # ── 底盤 ────────────────────────────────────────────────────
    async def navigate(self, place: str) -> None:
        """ROS 2: Nav2 NavigateToPose action to the stored pose of `place`; nvblox costmap for obstacles."""
        if place not in PLACES:
            raise RobotError(f"Unknown place '{place}'. Allowed places: {list(PLACES)}.")
        if not self.cuvslam:
            raise RobotError("Localization is not running. Start cuVSLAM before navigating.")
        if not self.nvblox:
            raise RobotError("No obstacle map. Start nvblox before navigating.")
        if self.arm not in ("stow", "home"):
            raise RobotError(f"Arm is at '{self.arm}'. Move the arm to 'stow' before driving.")
        dist = math.dist(self.xy, PLACES[place])
        await asyncio.sleep(min(0.5, 0.05 * dist))
        self.place, self.xy = place, PLACES[place]
        self.log.append(f"navigate -> {place} ({dist:.1f} m)")

    async def navigate_pose(self, x: float, y: float, yaw_deg: float) -> None:
        """ROS 2: Nav2 NavigateToPose to an arbitrary map pose (Ros2Backend checks bounds)."""
        if not (self.cuvslam and self.nvblox):
            raise RobotError("Start cuVSLAM and nvblox before navigating.")
        if self.arm not in ("stow", "home"):
            raise RobotError(f"Arm is at '{self.arm}'. Move the arm to 'stow' before driving.")
        await asyncio.sleep(0.1)
        self.xy = (x, y)
        self.place = next((n for n, p in PLACES.items() if math.dist(p, (x, y)) < 0.6), "between places")
        self.log.append(f"navigate -> ({x:.2f}, {y:.2f}, {yaw_deg:.0f} deg)")

    # ── 手臂 / 夾爪 ──────────────────────────────────────────────
    async def arm_to(self, pose: str) -> None:
        """ROS 2: MoveIt 2 / cuMotion plan + execute to the named target `pose`."""
        if pose not in ARM_POSES:
            raise RobotError(f"Unknown arm pose '{pose}'. Allowed poses: {list(ARM_POSES)}.")
        if pose in ("pre_pick", "pick", "place") and self.place not in WORK_SURFACES:
            raise RobotError(f"No work surface at '{self.place}'. Drive to one of {list(WORK_SURFACES)} first.")
        await asyncio.sleep(0.1)
        self.arm = pose
        self.log.append(f"arm -> {pose}")

    async def grasp(self, obj: str) -> None:
        """ROS 2: gripper action close, then check the gripper's object-detected feedback."""
        if self.arm != "pick":
            raise RobotError(f"Arm is at '{self.arm}'. Move the arm to 'pick' before grasping.")
        if self.holding:
            raise RobotError(f"Already holding '{self.holding}'. Release it first.")
        if obj not in self.objects.get(self.place, []):
            raise RobotError(f"'{obj}' is not here. Objects at {self.place}: {self.objects.get(self.place, [])}.")
        await asyncio.sleep(0.1)
        self.objects[self.place].remove(obj)
        self.holding = obj
        self.log.append(f"grasp {obj}")

    async def release(self) -> None:
        """ROS 2: gripper action open."""
        if self.holding is None:
            raise RobotError("Not holding anything.")
        if self.arm != "place":
            raise RobotError(f"Arm is at '{self.arm}'. Move the arm to 'place' before releasing.")
        await asyncio.sleep(0.1)
        self.objects[self.place].append(self.holding)
        self.log.append(f"release {self.holding} at {self.place}")
        self.holding = None

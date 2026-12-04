"""車子沒連上時給 agent 用的「連線」（2026-12-04）。

UI server 連不上車上的 rosbridge 時（車子關機、重開後 rosbridge 還沒起來），agent 還是要能回答不需要車的問題：
查記憶（recall）、管排程（schedule_task、list_schedules…）、一般問答。這個物件只提供這些需要的東西：
perceptor.yaml 的設定和地點、「沒連上」的狀態。要用到車的 tool 在 RobotSkills.check／call 就先拒絕
（skills/__init__.py），根本不會叫到這裡；這裡也沒有任何能送東西給車的方法。連上車子後 UI server 換成真的
Ros2Backend（frontend/server.py）。
"""
from __future__ import annotations

from pathlib import Path

import yaml

from robot.ros2_backend import DEFAULT_CONFIG, select_camera

OFFLINE_WHY = ("The robot is NOT connected (the agent cannot reach its rosbridge): it cannot move, take photos, see "
               "people or objects, or report where it is. Only the tools listed under # Skills work now. If the "
               "request needs the robot, finish and tell the operator the robot is not connected; do not guess its "
               "position or what it sees.")


class OfflineBackend:
    """跟 Ros2Backend 一樣有 cfg、places，但 connected=False、沒有位置、沒有任何會送到車上的方法。"""

    connected = False

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG):
        cfg = yaml.safe_load(Path(config_path).read_text())
        select_camera(cfg)
        self.cfg = cfg
        self.t = cfg["topics"]
        self.places: dict[str, dict] = cfg["places"]
        self.cuvslam = False
        self.nvblox = False
        self.estopped = False
        self.holding = None
        self.arm = None

    def new_mission(self) -> None:
        """每句話開始時 agent 會呼叫；沒有導航目標可以算。"""

    def localization(self) -> dict:
        return {"tracking": False, "x": None, "y": None, "yaw_deg": None, "place": None}

    def localization_health(self) -> dict:
        return {"ok": False, "why": OFFLINE_WHY}

    def estop_release(self) -> None:
        self.estopped = False

"""Ros2Backend：透過 rosbridge（WebSocket + JSON）把 NOOA agent 接到 Perceptor。

它不是 NOOA 的 Agent，只是一個普通 Python class，跟 MockBackend 有同樣的方法名稱，
所以 RobotOperator 不用改，只要把 MockBackend() 換成 Ros2Backend(...)。

為什麼用 rosbridge：NOOA 需要 Python 3.12，Perceptor 的 container 是 Humble（Python 3.10），
無法在同一個 Python 裡 import rclpy。rosbridge 讓 NOOA 在外面跑，用 WebSocket 跟 ROS 2 溝通，
Foxglove 也是用類似方式連線。

導航怎麼送：
  1. 發布 PoseStamped 到 /goal_pose（跟 Foxglove 拉點完全一樣，Nav2 bt_navigator 收到就開始導航）
  2. 訂閱 /navigate_to_pose/_action/status，找到這次新出現的 goal，等它變成 SUCCEEDED / ABORTED / CANCELED
  3. 逾時就呼叫 /navigate_to_pose/_action/cancel_goal 取消
這個做法不需要 rosbridge 支援 action（Humble 的 rosbridge 版本不一定有），只用 topic 和 service。

只負責底盤和感知。這台沒有接手臂，手臂相關方法一律丟 RobotError。
"""
from __future__ import annotations

import asyncio
import itertools
import json
import math
import time
from pathlib import Path

import websockets
import yaml

from robot.backend import RobotError

# action_msgs/msg/GoalStatus
_STATUS_NAMES = {0: "UNKNOWN", 1: "ACCEPTED", 2: "EXECUTING", 3: "CANCELING",
                 4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}
_TERMINAL = {4, 5, 6}

DEFAULT_CONFIG = Path(__file__).with_name("perceptor.yaml")


def yaw_to_quaternion(yaw_deg: float) -> dict:
    h = math.radians(yaw_deg) / 2
    return {"x": 0.0, "y": 0.0, "z": math.sin(h), "w": math.cos(h)}


def quaternion_to_yaw(q: dict) -> float:
    return math.degrees(math.atan2(2 * (q["w"] * q["z"] + q["x"] * q["y"]),
                                   1 - 2 * (q["y"] ** 2 + q["z"] ** 2)))


class RosbridgeClient:
    """最小的 rosbridge v2 協定客戶端：publish / subscribe / call_service。"""

    def __init__(self, url: str):
        self.url = url
        self._ws = None
        self._reader: asyncio.Task | None = None
        self._ids = itertools.count(1)
        self._pending: dict[str, asyncio.Future] = {}
        self._latest: dict[str, tuple[float, dict]] = {}      # topic -> (收到時間, msg)
        self._waiters: dict[str, list[asyncio.Queue]] = {}
        self._advertised: set[str] = set()
        self._subscribed: set[str] = set()

    async def connect(self, timeout: float = 5.0) -> None:
        try:
            self._ws = await asyncio.wait_for(websockets.connect(self.url, max_size=None), timeout)
        except (OSError, asyncio.TimeoutError) as e:
            raise RobotError(f"Cannot reach rosbridge at {self.url} ({e!r}). "
                             "Is rosbridge_server running in the Perceptor container?") from e
        self._reader = asyncio.create_task(self._read_loop())

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
        if self._ws:
            await self._ws.close()

    async def _send(self, msg: dict) -> None:
        if self._ws is None:
            raise RobotError("Not connected to rosbridge. Call connect() first.")
        await self._ws.send(json.dumps(msg))

    async def _read_loop(self) -> None:
        async for raw in self._ws:
            msg = json.loads(raw)
            op = msg.get("op")
            if op == "publish":
                topic = msg["topic"]
                self._latest[topic] = (time.monotonic(), msg["msg"])
                for q in self._waiters.get(topic, []):
                    q.put_nowait(msg["msg"])
            elif op == "service_response":
                fut = self._pending.pop(msg.get("id"), None)
                if fut and not fut.done():
                    fut.set_result(msg)
        # 連線斷了：讓還在等的 service 呼叫失敗，而不是永遠卡住
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(RobotError("rosbridge connection closed."))

    async def publish(self, topic: str, msg_type: str, msg: dict) -> None:
        if topic not in self._advertised:
            await self._send({"op": "advertise", "topic": topic, "type": msg_type})
            self._advertised.add(topic)
            await asyncio.sleep(0.2)   # 讓訂閱端有時間配對，避免第一則訊息掉掉
        await self._send({"op": "publish", "topic": topic, "msg": msg})

    async def subscribe(self, topic: str, msg_type: str, throttle_ms: int = 0) -> None:
        if topic in self._subscribed:
            return
        await self._send({"op": "subscribe", "topic": topic, "type": msg_type,
                          "throttle_rate": throttle_ms, "queue_length": 1})
        self._subscribed.add(topic)

    def latest(self, topic: str, max_age_s: float) -> dict | None:
        item = self._latest.get(topic)
        if item and time.monotonic() - item[0] <= max_age_s:
            return item[1]
        return None

    async def wait_message(self, topic: str, timeout: float) -> dict:
        q: asyncio.Queue = asyncio.Queue()
        self._waiters.setdefault(topic, []).append(q)
        try:
            return await asyncio.wait_for(q.get(), timeout)
        finally:
            self._waiters[topic].remove(q)

    def stream(self, topic: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._waiters.setdefault(topic, []).append(q)
        return q

    def unstream(self, topic: str, q: asyncio.Queue) -> None:
        self._waiters[topic].remove(q)

    async def call_service(self, service: str, srv_type: str, args: dict, timeout: float = 5.0) -> dict:
        call_id = f"call_{next(self._ids)}"
        fut = asyncio.get_running_loop().create_future()
        self._pending[call_id] = fut
        await self._send({"op": "call_service", "id": call_id, "service": service,
                          "type": srv_type, "args": args})
        try:
            resp = await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError as e:
            self._pending.pop(call_id, None)
            raise RobotError(f"Service {service} did not answer within {timeout}s.") from e
        if not resp.get("result", False):
            raise RobotError(f"Service {service} failed: {resp.get('values')}")
        return resp.get("values", {})


class Ros2Backend:
    """跟 MockBackend 同樣的介面，背後是真的 Perceptor（Nav2 + nvblox + cuVSLAM）。"""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG, url: str | None = None):
        cfg = yaml.safe_load(Path(config_path).read_text())
        self.cfg = cfg
        self.t = cfg["topics"]
        self.places: dict[str, dict] = cfg["places"]
        self.ros = RosbridgeClient(url or cfg["rosbridge_url"])
        self.cuvslam = False
        self.nvblox = False
        self.holding = None      # 沒有手臂，永遠是 None
        self.arm = None
        self.log: list[str] = []
        self._goals_sent = 0
        self._failures: dict[tuple, int] = {}   # (x, y) -> 失敗次數

    # ── 連線 ────────────────────────────────────────────────────
    async def connect(self) -> None:
        await self.ros.connect()
        await self.ros.subscribe(self.t["vslam_status"],
                                 "isaac_ros_visual_slam_interfaces/msg/VisualSlamStatus", throttle_ms=500)
        await self.ros.subscribe(self.t["robot_pose"], "nav_msgs/msg/Odometry", throttle_ms=200)
        await self.ros.subscribe(self.t["nav_status"], "action_msgs/msg/GoalStatusArray")

    async def close(self) -> None:
        await self.ros.close()

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *exc):
        await self.close()

    # ── 感知 / 定位 ──────────────────────────────────────────────
    # Perceptor 由它自己的 launch 啟動 cuVSLAM 和 nvblox，這裡不啟動 node，只「確認它們在跑」。
    # 方法名稱保留 start_* 是為了跟 MockBackend 相容。
    async def start_cuvslam(self) -> None:
        """Check cuVSLAM is publishing status and tracking (vo_state == 1)."""
        msg = self.ros.latest(self.t["vslam_status"], max_age_s=2.0)
        if msg is None:
            try:
                msg = await self.ros.wait_message(self.t["vslam_status"], timeout=3.0)
            except asyncio.TimeoutError:
                raise RobotError(f"No message on {self.t['vslam_status']} for 3 s. cuVSLAM is not running; "
                                 "start the Perceptor launch on the robot (a person must do this).") from None
        if msg.get("vo_state") != 1:
            raise RobotError(f"cuVSLAM is running but not tracking (vo_state={msg.get('vo_state')}). "
                             "Ask a person to check the cameras; do not drive.")
        self.cuvslam = True
        self.log.append("check cuVSLAM: tracking")

    async def start_nvblox(self) -> None:
        """Check the nvblox node exists (via rosapi)."""
        if not self.cuvslam:
            raise RobotError("Check cuVSLAM first; nvblox needs its pose.")
        await self._require_node("nvblox")
        self.nvblox = True
        self.log.append("check nvblox: running")

    async def _require_node(self, key: str) -> None:
        name = self.cfg["required_nodes"][key]
        nodes = (await self.ros.call_service("/rosapi/nodes", "rosapi_msgs/srv/Nodes", {})).get("nodes", [])
        if name not in nodes:
            raise RobotError(f"Node {name} is not running. Ask a person to start it on the robot.")

    def _pose(self) -> dict | None:
        msg = self.ros.latest(self.t["robot_pose"], max_age_s=1.0)
        if msg is None:
            return None
        p = msg["pose"]["pose"]
        return {"x": p["position"]["x"], "y": p["position"]["y"], "yaw": quaternion_to_yaw(p["orientation"])}

    def _nearest_place(self, pose: dict | None) -> str | None:
        if pose is None:
            return None
        name, d = min(((n, math.dist((pose["x"], pose["y"]), (p["x"], p["y"]))) for n, p in self.places.items()),
                      key=lambda t: t[1])
        return name if d <= self.cfg["place_tolerance_m"] else None

    @property
    def place(self) -> str:
        """最接近的有名字地點；不在任何地點附近就是 'between places'。"""
        return self._nearest_place(self._pose()) or "between places"

    def localization(self) -> dict:
        pose = self._pose()
        if pose is None:
            return {"tracking": False, "x": None, "y": None, "yaw_deg": None, "place": None}
        return {"tracking": self.cuvslam, "x": round(pose["x"], 2), "y": round(pose["y"], 2),
                "yaw_deg": round(pose["yaw"], 1), "place": self._nearest_place(pose)}

    def detect(self) -> list[str]:
        # TODO: 接上偵測 node（例如 isaac_ros_rtdetr 的 /detections_output）
        return []

    # ── 底盤 ────────────────────────────────────────────────────
    async def navigate(self, place: str) -> None:
        """Drive to a named place from perceptor.yaml."""
        if place not in self.places:
            raise RobotError(f"Unknown place '{place}'. Allowed places: {list(self.places)}.")
        p = self.places[place]
        await self._go(p["x"], p["y"], p["yaw"], label=place)

    async def navigate_pose(self, x: float, y: float, yaw_deg: float) -> None:
        """Drive to an arbitrary map-frame pose, only inside the configured bounds."""
        b = self.cfg["bounds"]
        if not (b["x_min"] <= x <= b["x_max"] and b["y_min"] <= y <= b["y_max"]):
            raise RobotError(f"Pose ({x}, {y}) is outside the allowed area {b}.")
        await self._go(x, y, yaw_deg, label=f"({x:.2f}, {y:.2f}, {yaw_deg:.0f}°)")

    async def _go(self, x: float, y: float, yaw_deg: float, label: str) -> None:
        if not self.cuvslam:
            raise RobotError("Localization not confirmed. Check cuVSLAM before navigating.")
        if not self.nvblox:
            raise RobotError("Obstacle map not confirmed. Check nvblox before navigating.")
        key = (round(x, 1), round(y, 1))
        if self._failures.get(key, 0) >= self.cfg["max_attempts_per_goal"]:
            raise RobotError(f"Navigation to {label} already failed {self._failures[key]} times. "
                             "Do not retry or probe nearby points; stop and report to the operator.")
        if self._goals_sent >= self.cfg["max_goals_per_mission"]:
            raise RobotError(f"Goal limit reached ({self.cfg['max_goals_per_mission']} per mission). "
                             "Stop and report to the operator.")
        await self._require_node("nav2")
        self._goals_sent += 1

        status_topic = self.t["nav_status"]
        before = self.ros.latest(status_topic, max_age_s=1e9) or {"status_list": []}
        known = {_goal_key(s) for s in before["status_list"]}
        updates = self.ros.stream(status_topic)

        start = self._pose()
        dist = math.dist((start["x"], start["y"]), (x, y)) if start else 0.0
        timeout = self.cfg["nav_timeout_base_s"] + dist / self.cfg["nav_assumed_speed_mps"]

        goal = {
            "header": {"frame_id": self.cfg["frame_id"], "stamp": {"sec": 0, "nanosec": 0}},
            "pose": {"position": {"x": float(x), "y": float(y), "z": 0.0},
                     "orientation": yaw_to_quaternion(yaw_deg)},
        }
        try:
            await self.ros.publish(self.t["goal_pose"], "geometry_msgs/msg/PoseStamped", goal)
            self.log.append(f"goal -> {label}")

            # 1. 等 Nav2 接受：status 裡出現一個之前沒有的 goal
            my_goal = None
            deadline = time.monotonic() + 5.0
            while my_goal is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RobotError("Nav2 did not accept the goal within 5 s. "
                                     f"Is bt_navigator subscribed to {self.t['goal_pose']}?")
                try:
                    msg = await asyncio.wait_for(updates.get(), remaining)
                except asyncio.TimeoutError:
                    continue
                new = [s for s in msg["status_list"] if _goal_key(s) not in known]
                if new:
                    my_goal = _goal_key(new[-1])

            # 2. 等結果
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    await self.cancel()
                    raise RobotError(f"Navigation to {label} took longer than {timeout:.0f} s; goal cancelled.")
                try:
                    msg = await asyncio.wait_for(updates.get(), remaining)
                except asyncio.TimeoutError:
                    continue
                code = next((s["status"] for s in msg["status_list"] if _goal_key(s) == my_goal), None)
                if code in _TERMINAL:
                    break
        finally:
            self.ros.unstream(status_topic, updates)

        if code != 4:
            self._failures[key] = self._failures.get(key, 0) + 1
            self.log.append(f"nav {label}: {_STATUS_NAMES[code]}")
            hint = (" The path may be blocked or the goal is in an obstacle (check nvblox costmap)."
                    if code == 6 else " Someone cancelled it.")
            raise RobotError(f"Navigation to {label} ended with {_STATUS_NAMES[code]}.{hint}")
        # 到達後等一筆新的位置，之後 localization() / place 才不會讀到出發前的舊值
        try:
            await self.ros.wait_message(self.t["robot_pose"], timeout=1.0)
        except asyncio.TimeoutError:
            pass
        self.log.append(f"arrived {label}")

    async def cancel(self) -> None:
        """Cancel every active Nav2 goal (zero goal_id + zero stamp = cancel all)."""
        await self.ros.call_service(
            self.t["nav_cancel_service"], "action_msgs/srv/CancelGoal",
            {"goal_info": {"goal_id": {"uuid": [0] * 16}, "stamp": {"sec": 0, "nanosec": 0}}})
        self.log.append("cancel all nav goals")

    # ── 手臂：這台沒有接 ─────────────────────────────────────────
    async def arm_to(self, pose: str) -> None:
        raise RobotError("This robot has no arm connected. Only navigation is available.")

    async def grasp(self, obj: str) -> None:
        raise RobotError("This robot has no arm connected. Only navigation is available.")

    async def release(self) -> None:
        raise RobotError("This robot has no arm connected. Only navigation is available.")


def _goal_key(status: dict) -> tuple:
    return tuple(status["goal_info"]["goal_id"]["uuid"])

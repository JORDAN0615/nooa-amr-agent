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
import base64
from collections import deque
import itertools
import json
import math
import re
import time
from pathlib import Path

import websockets
import yaml

from robot.backend import RobotError
from robot.paths import project_path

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
        self._callbacks: dict[str, list] = {}                  # topic -> [fn(msg)]，每則訊息都呼叫
        self._advertised: set[str] = set()
        self._subscribed: set[str] = set()

    async def connect(self, timeout: float = 5.0) -> None:
        try:
            # ping_timeout 放寬：車上 rosbridge 被大張影像塞住時會晚回 pong（2026-12-01 20 s 就被斷線）
            self._ws = await asyncio.wait_for(websockets.connect(self.url, max_size=None, ping_interval=20,
                                                                 ping_timeout=60), timeout)
        except (OSError, asyncio.TimeoutError) as e:
            raise RobotError(f"Cannot reach rosbridge at {self.url} ({e!r}). "
                             "Is rosbridge_server running in the Perceptor container?") from e
        self._reader = asyncio.create_task(self._read_loop())

    @property
    def alive(self) -> bool:
        """連線還在（讀取迴圈沒結束）。"""
        return self._reader is not None and not self._reader.done()

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
        if self._ws:
            await self._ws.close()

    async def _send(self, msg: dict) -> None:
        if self._ws is None:
            raise RobotError("Not connected to rosbridge. Call connect() first.")
        try:
            await self._ws.send(json.dumps(msg))
        except websockets.ConnectionClosed as e:        # 斷線後再送：給上層看得懂的 RobotError，不是 websockets 的例外
            raise RobotError(f"rosbridge connection closed ({e}).") from e

    async def _read_loop(self) -> None:
        try:
            await self._read_messages()
        except websockets.ConnectionClosed:
            pass        # 不正常斷線（車子當機、WiFi 斷、keepalive 逾時）：跟正常關閉一樣處理
        finally:
            # 連線斷了：還在等的 service／action 呼叫馬上失敗，不要各自等到逾時（導航可能要等好幾分鐘）。
            # 以前只有正常關閉才會走到這裡，不正常斷線時 async for 直接丟例外，這段不會執行（2026-12-07）
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(RobotError("rosbridge connection closed."))
            self._pending.clear()

    async def _read_messages(self) -> None:
        async for raw in self._ws:
            try:
                msg = json.loads(raw)
            except ValueError:
                continue        # 一則壞掉的訊息不能讓整條連線停掉
            op = msg.get("op")
            if op == "publish":
                topic = msg["topic"]
                self._latest[topic] = (time.monotonic(), msg["msg"])
                for q in self._waiters.get(topic, []):
                    q.put_nowait(msg["msg"])
                for fn in self._callbacks.get(topic, []):
                    try:
                        fn(msg["msg"])
                    except Exception as e:          # 一個 callback 出錯不能讓整條連線停掉
                        import traceback
                        traceback.print_exc()
                        self.callback_errors = getattr(self, "callback_errors", 0) + 1
            elif op in ("service_response", "action_result"):
                fut = self._pending.pop(msg.get("id"), None)
                if fut and not fut.done():
                    fut.set_result(msg)

    async def publish(self, topic: str, msg_type: str, msg: dict) -> None:
        if topic not in self._advertised:
            await self._send({"op": "advertise", "topic": topic, "type": msg_type})
            self._advertised.add(topic)
            await asyncio.sleep(0.2)   # 讓訂閱端有時間配對，避免第一則訊息掉掉
        await self._send({"op": "publish", "topic": topic, "msg": msg})

    async def subscribe(self, topic: str, msg_type: str, throttle_ms: int = 0, queue_length: int = 1) -> None:
        """queue_length=1：rosbridge 每次只送最新一則，同一瞬間的多則訊息會被丟掉。
        /rosout 這種一次來好幾行的 topic 要開大（2026-11-27 cuVSLAM 的 Trying to localize 就這樣被丟掉）。"""
        if topic in self._subscribed:
            return
        await self._send({"op": "subscribe", "topic": topic, "type": msg_type,
                          "throttle_rate": throttle_ms, "queue_length": queue_length})
        self._subscribed.add(topic)

    def on_message(self, topic: str, fn) -> None:
        self._callbacks.setdefault(topic, []).append(fn)

    def off_message(self, topic: str, fn) -> None:
        """取消 on_message；這個 topic 沒有其他 callback 了，unsubscribe 才會真的取消訂閱。"""
        fns = self._callbacks.get(topic, [])
        if fn in fns:
            fns.remove(fn)

    def latest_time(self, topic: str) -> float | None:
        """這個 topic 最新一則的收到時間（time.monotonic）；沒收過回傳 None。"""
        item = self._latest.get(topic)
        return item[0] if item else None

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


    async def unsubscribe(self, topic: str) -> None:
        # 有人用 on_message 一直在收（例如網頁 UI 的相機）就不取消：snapshot / capture_rgbd 用完會取消訂閱，
        # 2026-12-01 網頁 UI 的相機在 look_for 之後就斷了。還有人在等（wait_message、stream）也不取消：
        # 同時拍照和抓深度時，先做完的會把另一個的訂閱取消掉，另一個只能等到逾時（2026-12-07）
        if self._callbacks.get(topic) or self._waiters.get(topic):
            return
        if topic in self._subscribed:
            await self._send({"op": "unsubscribe", "topic": topic})
            self._subscribed.discard(topic)

    async def send_action_goal(self, action: str, action_type: str, args: dict, timeout: float) -> dict:
        """rosbridge v2 的 ROS 2 action（send_action_goal → action_result）。
        回傳 {"status": GoalStatus（4 成功、5 取消、6 中止）, "values": result}。
        逾時或被取消（操作員說停、Ctrl-C）都會送 cancel：只取消 Python 這邊的話，車上的 Nav2 會把動作做完。"""
        goal_id = f"goal_{next(self._ids)}"
        fut = asyncio.get_running_loop().create_future()
        self._pending[goal_id] = fut
        await self._send({"op": "send_action_goal", "id": goal_id, "action": action,
                          "action_type": action_type, "args": args, "feedback": False})
        try:
            resp = await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError as e:
            self._pending.pop(goal_id, None)
            await self._cancel_action_goal(goal_id, action)
            raise RobotError(f"Action {action} did not finish within {timeout:.0f} s; cancelled.") from e
        except asyncio.CancelledError:
            self._pending.pop(goal_id, None)
            await self._cancel_action_goal(goal_id, action)
            raise
        return {"status": resp.get("status"), "values": resp.get("values", {}), "result": resp.get("result")}

    async def _cancel_action_goal(self, goal_id: str, action: str) -> None:
        try:
            await asyncio.wait_for(self._send({"op": "cancel_action_goal", "id": goal_id, "action": action}), 2.0)
        except Exception:
            pass        # 連線斷了也送不出去；呼叫端照原本的錯誤往上丟


class TfBuffer:
    """平面 TF 緩衝：記住每個 child frame 最新的 parent 與 (x, y, yaw)，沿 parent 往上組出 target → source。

    Perceptor 開 --wheel-odom 時，車子在 map 上的位置 = map→odom（planar_map_odom）∘ odom→base_link（輪速計），
    兩段都在 /tf 上約 20 Hz。這裡只處理平面（x, y, yaw），planar_map_odom 已經把 z / roll / pitch 固定為 0。
    """

    GAP_LOG_S = 0.5          # 到達間隔超過這麼久就記下來（車上晚發還是路上卡住）

    def __init__(self):
        self._links: dict[str, tuple[str, float, float, float, float]] = {}   # child -> (parent, x, y, yaw_rad, t)
        self._stamp: dict[str, float] = {}       # child -> 上一則的 header.stamp（車上時間）
        self.gaps: list[dict] = []               # 最近的 TF 空檔（2026-12-03：導航中 odom->base_link 1.5 s 沒到）

    def update(self, msg: dict, static: bool = False) -> None:
        now = float("inf") if static else time.monotonic()   # /tf_static 永遠不算過期
        for tf in msg.get("transforms", []):
            t, r = tf["transform"]["translation"], tf["transform"]["rotation"]
            child = tf["child_frame_id"].lstrip("/")
            st = tf["header"].get("stamp", {})
            stamp = st.get("sec", 0) + st.get("nanosec", 0) * 1e-9
            prev = self._links.get(child)
            if not static and prev is not None and prev[4] != float("inf") and now - prev[4] > self.GAP_LOG_S:
                # 到達間隔 vs 車上時間戳間隔：時間戳也斷了 = 車上晚發（cuVSLAM／輪速）；時間戳連續 = rosbridge／WiFi 卡住
                sgap = stamp - self._stamp.get(child, stamp)
                self.gaps.append({"t": time.time(), "link": f"{prev[0]}->{child}", "arrive_gap_s": round(now - prev[4], 2),
                                  "stamp_gap_s": round(sgap, 2),
                                  "where": "robot (published late)" if sgap > 0.6 * (now - prev[4]) else "network/rosbridge"})
                del self.gaps[:-100]
            self._stamp[child] = stamp
            self._links[child] = (tf["header"]["frame_id"].lstrip("/"), t["x"], t["y"],
                                  math.radians(quaternion_to_yaw(r)), now)

    def link_time(self, child: str) -> float | None:
        link = self._links.get(child)
        return link[4] if link else None

    def lookup(self, target: str, source: str, max_age_s: float) -> tuple[float, float, float]:
        """回傳 source 在 target frame 的 (x, y, yaw_rad)。任何一段太舊或斷掉就丟 LookupError。"""
        x, y, yaw = 0.0, 0.0, 0.0
        frame, now = source, time.monotonic()
        for _ in range(20):
            if frame == target:
                return x, y, yaw
            link = self._links.get(frame)
            if link is None:
                raise LookupError(f"No TF from '{frame}' toward '{target}'.")
            parent, px, py, pyaw, t = link
            if now - t > max_age_s:
                raise LookupError(f"TF {parent} -> {frame} is {now - t:.1f} s old.")
            c, sn = math.cos(pyaw), math.sin(pyaw)      # 組合：parent←frame ∘ frame←source
            x, y, yaw = px + c * x - sn * y, py + sn * x + c * y, pyaw + yaw
            frame = parent
        raise LookupError("TF chain too long (loop?).")


def select_camera(cfg: dict, profile: str | None = None) -> dict:
    """cfg["camera"] = 選定的相機（camera_profile，或環境變數 NOOA_CAMERA）。舊設定檔只有 camera: 就照用。"""
    import os
    profiles = cfg.get("camera_profiles")
    if profiles:
        name = profile or os.environ.get("NOOA_CAMERA") or cfg.get("camera_profile")
        if name not in profiles:
            raise RobotError(f"Unknown camera profile {name!r}; known: {list(profiles)}")
        cfg["camera"] = {**profiles[name], "profile": name}
    return cfg


def decode_compressed_depth(msg: dict):
    """sensor_msgs/CompressedImage（image_transport 的 compressedDepth）→ (array, width, height, scale)。

    data = 12 bytes 標頭（int32 格式、float depthQuantA、float depthQuantB）＋ 16-bit PNG。
    32FC1：PNG 存的是量化的 1/深度 q，深度 = A / (q - B)，q = 0 是沒有值（→ NaN）。16UC1：PNG 直接是公釐。"""
    import array
    import io
    import struct

    import numpy as np
    from PIL import Image

    raw = msg["data"]
    raw = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
    fmt = msg.get("format", "")
    if "compressedDepth" not in fmt or raw[12:16] != b"\x89PNG":
        raise RobotError(f"Unsupported compressed depth format {fmt!r} (only compressedDepth png).")
    qa, qb = struct.unpack("<ff", raw[4:12])
    with Image.open(io.BytesIO(raw[12:])) as im:
        q = np.asarray(im, dtype=np.uint16) if im.mode != "I" else np.asarray(im).astype(np.uint16)
    h, w = q.shape
    if fmt.strip().upper().startswith("32FC1"):
        d = np.full(q.shape, np.nan, dtype=np.float32)
        ok = q > 0
        d[ok] = qa / (q[ok].astype(np.float32) - qb)
        arr, scale = array.array("f"), 1.0
        arr.frombytes(d.tobytes())
    else:                                                # 16UC1：公釐
        arr, scale = array.array("H"), 0.001
        arr.frombytes(q.tobytes())
    return arr, w, h, scale


def encode_compressed_depth(depth_m, quantization: float = 100.0, depth_max: float = 10.0) -> dict:
    """decode_compressed_depth 的反向（假車和測試用；跟 image_transport compressedDepth 的 32FC1 編碼一樣）。"""
    import io
    import struct

    import numpy as np
    from PIL import Image

    d = np.asarray(depth_m, dtype=np.float32)
    qa = quantization * (quantization + 1.0)
    qb = 1.0 - qa / depth_max
    q = np.zeros(d.shape, dtype=np.uint16)
    ok = np.isfinite(d) & (d > 0) & (d < depth_max)
    q[ok] = np.clip(qa / d[ok] + qb, 1, 65535).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(q).save(buf, format="PNG")
    data = struct.pack("<iff", 0, qa, qb) + buf.getvalue()
    return {"format": "32FC1; compressedDepth png", "data": base64.b64encode(data).decode()}


class Ros2Backend:
    """跟 MockBackend 同樣的介面，背後是真的 Perceptor（Nav2 + nvblox + cuVSLAM）。"""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG, url: str | None = None):
        cfg = yaml.safe_load(Path(config_path).read_text())
        select_camera(cfg)
        self.cfg = cfg
        self.t = cfg["topics"]
        self.places: dict[str, dict] = cfg["places"]
        self.ros = RosbridgeClient(url or cfg["rosbridge_url"])
        self.cuvslam = False
        self.nvblox = False
        self._tf_stale_since: float | None = None   # TF 開始太舊的時間（短暫空檔有寬限）
        self.estopped = False    # 緊急停止鎖住：所有會動車的指令都拒絕，直到有人在 UI 解除
        self.holding = None      # 沒有手臂，永遠是 None
        self.arm = None
        self.log: list[str] = []
        self._goals_sent = 0
        self._failures: dict[tuple, int] = {}   # (x, y) -> 這句話裡失敗幾次（new_mission 清掉）
        self.tf_cfg = cfg["tf"]
        self.health_cfg = cfg.get("localization_health", {"enabled": False})
        self._reason_since: tuple[str, float] | None = None   # (reason, 第一次看到的時間)
        # 累積偏移偵測與「最後健康錨點」
        self._anchors: deque = deque(maxlen=3000)   # (t, x, y, yaw_rad, settled) map->odom 取樣
        self._last_wheel_yaw: tuple[float, float] | None = None
        self._spin_until = 0.0                      # 在這之前車子在快轉（或剛轉完）：map->odom 不能拿來判斷
        self._good: deque = deque(maxlen=600)       # (t, x, y, yaw_rad) 健康時的 map->odom
        self._wheel: deque = deque(maxlen=6000)     # (t, x, y) odom->base_link 取樣
        self._first_bad: float | None = None
        self._last_sample = 0.0
        self.tf = TfBuffer()
        # 重新定位期間凍結「可信錨點」：cuVGL 配錯時 guard 可能照樣回報 ok，不能把錯的位置記成可信
        self.freeze_anchors = False
        # cuVGL 背景搜尋：它只有「開始找」沒有「停止」，找到才停（見 vgl_guard 設定的說明）
        self.vgl_guard = self.health_cfg.get("vgl_guard", {"enabled": False})
        self._vgl_searching: bool | None = None     # 最近一則 cuVGL diagnostics 的 trigger_next_localization
        self._vgl_diag_at: float | None = None
        self._vgl_expected = False                  # LocalizationService 觸發時設成 True
        self._vgl_unexpected: tuple[float, dict] | None = None   # 不是我們要求的 cuVGL 結果
        self._vgl_unexpected_startup = False
        # 重定位失敗／衝突交給人處理時鎖住導航（防止 undo 發 /initialpose 把紅燈洗白成綠燈 ok；2026-12-09）
        self._needs_human_reloc: tuple[str, int] | None = None   # (原因, 鎖定時的 pose_estimates)
        self._wheel_only_logged = False        # 那時 guard 還沒定位（Perceptor 剛啟動的開機定位）
        self._loc_events: list[dict] = []           # cuVSLAM 定位事件：start / hint / end / ok / xy
        self._vgl_pose_times: deque = deque(maxlen=50)
        self._static3d: dict[str, tuple[str, dict]] = {}   # child -> (parent, geometry_msgs/Transform)；相機安裝位置用
        self._plan_fails: deque = deque(maxlen=50)  # (monotonic, 原因)：planner_server 說找不到路
        self._wall_matcher = None                   # 延遲載入 robot.wall_match.WallMatcher（參考地圖距離場）

    # ── 連線 ────────────────────────────────────────────────────
    async def connect(self) -> None:
        await self.ros.connect()
        self._connected_at = time.monotonic()
        await self.ros.subscribe(self.t["vslam_status"],
                                 "isaac_ros_visual_slam_interfaces/msg/VisualSlamStatus", throttle_ms=500)
        # 車子在 map 的位置用 TF 組（跟 Nav2 看到的一致）；/tf 每則訊息都要處理，所以不 throttle
        self.ros.on_message(self.tf_cfg["topic"], self._on_tf)
        await self.ros.subscribe(self.tf_cfg["topic"], "tf2_msgs/msg/TFMessage")
        self.ros.on_message("/tf_static", self._on_tf_static)
        # 注意：車上 /tf_static 有 7 個發布者，但 rosbridge 對新連上的客戶端只轉第一則 latched 訊息（2026-12-08 實測），
        # 所以相機安裝位置通常收不到，靠 perceptor.yaml 的 color_mount／depth_mount（object_nav._mount）
        await self.ros.subscribe("/tf_static", "tf2_msgs/msg/TFMessage")
        await self.ros.subscribe(self.t["nav_status"], "action_msgs/msg/GoalStatusArray")
        if self.health_cfg.get("enabled", True):
            self.ros.on_message(self.health_cfg["topic"], self._on_health)
            await self.ros.subscribe(self.health_cfg["topic"], "std_msgs/msg/String")
        if self.health_cfg.get("enabled", True) and self.vgl_guard.get("enabled"):
            self.ros.on_message(self.vgl_guard["diagnostics_topic"], self._on_diagnostics)
            await self.ros.subscribe(self.vgl_guard["diagnostics_topic"], "diagnostic_msgs/msg/DiagnosticArray")
            self.ros.on_message(self.vgl_guard["pose_topic"], self._on_vgl_pose)
            await self.ros.subscribe(self.vgl_guard["pose_topic"], "geometry_msgs/msg/PoseWithCovarianceStamped")
        # /rosout：cuVSLAM 的定位事件（Trying to localize / Successfully localized / Failed），
        # 和 planner_server 找不到路（導航時用來提早停止）
        self.ros.on_message("/rosout", self._on_rosout)
        await self.ros.subscribe("/rosout", "rcl_interfaces/msg/Log", queue_length=100)
        # YOLO 框（很小，約 12 Hz）連上就訂：find_person 要的時候馬上有最新一則。臨時訂的話，
        # 剛好排在 snapshot 的 1920x1200 大圖後面，2 s 內到不了（2026-12-03 跟人時誤報跟隨節點沒在發）
        await self.ros.subscribe(self.cfg.get("follow", {}).get("boxes_topic", "/follow_person/boxes"),
                                 "std_msgs/msg/String")

    # ── cuVGL 背景搜尋 ──────────────────────────────────────────
    def _on_diagnostics(self, msg: dict) -> None:
        for st in msg.get("status", []):
            if st.get("name") == self.vgl_guard["diagnostics_name"]:
                kv = {v["key"]: v["value"] for v in st.get("values", [])}
                if "trigger_next_localization" in kv:
                    self._vgl_searching = kv["trigger_next_localization"] == "Yes"
                    self._vgl_diag_at = time.monotonic()

    # ── cuVSLAM 定位（收到 cuVGL 提示後）───────────────────────────
    # visual_slam_node.cpp 的 CallbackInitialPose 用 future.get() 等定位結果，沒有逾時；
    # 等待期間新的提示只能排隊。2026-11-26 16:37–16:38 兩次定位途中被 set_slam_pose 打斷
    # （我們送 /initialpose 還原位置），一次 43 s 才失敗、一次卡死，之後再也不處理任何提示。
    # 同一天其他 20 次沒被打斷的定位，19 次在 0.5–2 s（最慢 14.5 s）成功。
    def _on_rosout(self, m: dict) -> None:
        if m.get("name") == "planner_server":
            msg = m.get("msg", "")
            if "failed to create plan" in msg:
                self._plan_fails.append((time.monotonic(), msg.split(":", 1)[-1].strip()))
            return
        if m.get("name") != "visual_slam_node":
            return
        msg, now = m.get("msg", ""), time.monotonic()
        if msg.startswith("Trying to localize"):
            # cuVSLAM 一次只做一個定位：開始新的就代表前一個結束了。結果訊息漏收時（rosbridge 剛起、重連中），
            # 不關掉的話那筆會一直「定位中」，之後每個結果又關錯筆（2026-12-03：UI 卡在「定位中 84 s」）。
            for e in self._loc_events:
                if e["end"] is None:
                    e["end"], e["ok"] = now, None
            mm = re.search(r"around \[([-\d.]+), ([-\d.]+)", msg)
            self._loc_events.append({"start": now, "hint": (float(mm.group(1)), float(mm.group(2))) if mm else None,
                                     "end": None, "ok": None, "xy": None})
            del self._loc_events[:-50]
            return
        ok = msg.startswith("Successfully localized at")
        if ok or msg.startswith("Failed to localize"):
            ev = next((e for e in reversed(self._loc_events) if e["end"] is None), None)   # 最新那筆
            if ev is None:                  # 連上之前就開始的定位：補一筆，至少知道它結束了
                ev = {"start": now, "hint": None, "end": None, "ok": None, "xy": None}
                self._loc_events.append(ev)
            ev["end"], ev["ok"] = now, ok
            mm = re.search(r"\{([-\d.]+), ([-\d.]+)", msg) if ok else None
            ev["xy"] = (float(mm.group(1)), float(mm.group(2))) if mm else None

    def cuvslam_localizing_s(self) -> float | None:
        """cuVSLAM 正在定位幾秒了（沒在定位回傳 None）。"""
        ev = next((e for e in self._loc_events if e["end"] is None), None)
        return time.monotonic() - ev["start"] if ev else None

    def cuvslam_stuck(self) -> str | None:
        """cuVSLAM 的定位卡住了嗎？卡住時它不會再處理任何 cuVGL 提示，只能重啟 Perceptor。"""
        c = self.cfg.get("relocalization", {})
        busy = self.cuvslam_localizing_s()
        if busy is not None and busy > c.get("cuvslam_stuck_s", 30):
            return (f"cuVSLAM has been localizing for {busy:.0f} s (normally 0.5-2 s) and will not take "
                    "new hints; restart Perceptor")
        if busy is None and self._vgl_pose_times:
            t = self._vgl_pose_times[-1]
            started = any(e["start"] >= t - 0.5 for e in self._loc_events)
            if not started and time.monotonic() - t > c.get("cuvslam_start_s", 5):
                return ("cuVGL sent a pose but cuVSLAM did not start localizing (it is probably stuck on an "
                        "earlier hint); restart Perceptor")
        return None

    async def wait_cuvslam_idle(self, timeout: float) -> bool:
        """等 cuVSLAM 不在定位。逾時回傳 False。不要在它定位時送 /initialpose（會打斷、可能卡死）。"""
        end = time.monotonic() + timeout
        while self.cuvslam_localizing_s() is not None:
            if time.monotonic() > end:
                return False
            await asyncio.sleep(0.1)
        return True

    def cuvslam_result_for(self, hint_xy: tuple[float, float], since: float) -> dict | None:
        """這個 cuVGL 結果之後 cuVSLAM 做的定位。依時間對應：since 之後開始的第一次定位。
        （2026-12-02：原本要求 log 裡的提示座標跟 cuVGL 差 < 5 cm，但 cuVSLAM 印的座標常差幾十公分，
        結果明明連續 4 次 Successfully localized，程式卻當成「沒確認」。）提示座標差 < 0.5 m 的優先。"""
        after = [e for e in self._loc_events if e["start"] >= since - 0.5]
        near = [e for e in after if e["hint"] is not None and math.dist(e["hint"], hint_xy) < 0.5]
        return (near or after or [None])[0]

    def _on_vgl_pose(self, msg: dict) -> None:
        self._vgl_pose_times.append(time.monotonic())
        if not self._vgl_expected:
            self._vgl_unexpected = (time.monotonic(), msg)
            # guard 還沒定位（剛重啟 Perceptor、沒有狀態或 localized≠True）＝開機定位，不是把定位好的車子拉走
            hc = self.health_cfg
            st = self.ros.latest(hc.get("topic", ""), max_age_s=hc.get("max_age_s", 3.0)) if hc.get("topic") else None
            g = parse_status(st.get("data", "")) if st else {}
            self._vgl_unexpected_startup = g.get("localized") != "True" or g.get("reason") == "unlocalized"
            self.log.append("cuVGL published a pose nobody here asked for"
                            + (" (guard not localized yet: startup localization)" if self._vgl_unexpected_startup else ""))

    def vgl_searching(self) -> bool:
        """cuVGL 還在找嗎？（任何人觸發的都算，包括 cuVSLAM 定位失敗後自己要的提示）"""
        return bool(self._vgl_searching)

    def expect_vgl(self, on: bool) -> None:
        self._vgl_expected = on

    def clear_unexpected_vgl(self) -> None:
        self._vgl_unexpected = None

    def guard_pose_estimates(self) -> int:
        hc = self.health_cfg
        msg = self.ros.latest(hc.get("topic", ""), max_age_s=60.0) if hc.get("topic") else None
        if not msg:
            return 0
        try:
            return int(parse_status(msg.get("data", "")).get("pose_estimates", 0))
        except (TypeError, ValueError):
            return 0

    def lock_needs_human_relocalize(self, reason: str, min_pose_estimates: int | None = None) -> None:
        """重定位失敗／衝突交給人時鎖住導航，直到操作員從外部重設位置（pose_estimates 增加）才解鎖。"""
        est = self.guard_pose_estimates()
        if min_pose_estimates is not None:
            est = max(est, int(min_pose_estimates))
        self._needs_human_reloc = (reason, est)

    def clear_human_relocalize_lock(self) -> None:
        self._needs_human_reloc = None

    def _clear_startup_vgl(self, guard: dict) -> None:
        """guard 模式：Perceptor 每次啟動，cuVGL 都會自己發一次位置給 cuVSLAM（開機定位）。那時 guard 還沒定位，
        planar_map_odom 會等 cuVSLAM 定位完、拿它的結果重新對齊才接受。所以 cuVSLAM 說對上了、而且之後 guard 也回報
        localized=True＋reason 正常，就不是「沒人檢查就移動 SLAM」，不用一直擋著（2026-12-08 AMR開發：10:36 重啟後
        這個警告一直不消失）。車子定位好之後 cuVGL 在背景自己配對到的不清：guard 不會拿輪子推算的位置比對，
        配錯地方車子會被「瞬移」，要走一次重新定位（有合理性檢查）。"""
        u = self._vgl_unexpected
        if u is None or not self._vgl_unexpected_startup:
            return
        last = next((e for e in reversed(self._loc_events) if e["end"] is not None), None)
        seen = self.ros.latest_time(self.health_cfg["topic"])
        if (last is not None and last["ok"] and last["end"] >= u[0] and seen is not None and seen > last["end"]
                and guard.get("localized") == "True" and guard.get("reason") in self.health_cfg["ok_reasons"]):
            self._vgl_unexpected = None
            self.log.append("startup cuVGL pose: cuVSLAM localized and the guard accepted it; no longer flagged")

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
        """車子在 map 的位置（TF map → base_link）；TF 斷掉或太舊就回 None。yaw 單位：度。"""
        try:
            x, y, yaw = self.tf.lookup(self.tf_cfg["map_frame"], self.tf_cfg["base_frame"], self.tf_cfg["max_age_s"])
        except LookupError:
            return None
        return {"x": x, "y": y, "yaw": math.degrees(math.atan2(math.sin(yaw), math.cos(yaw)))}

    async def wait_pose(self) -> bool:
        """位置（TF）短暫晚到時等一下（最多 tf_grace_s），不要一晚到就拒絕出發（2026-12-03：TF 晚 1.4 s 就不出發）。"""
        end = time.monotonic() + self.health_cfg.get("tf_grace_s", 2.5)
        while self._pose() is None:
            if time.monotonic() > end:
                return False
            await asyncio.sleep(0.1)
        return True

    def tf_gap_hint(self) -> str:
        """最近一次 TF 空檔出在哪（給錯誤訊息用）。"""
        g = self.tf.gaps[-1] if self.tf.gaps else None
        if g is None or time.time() - g["t"] > 60:
            return "no recent TF gap recorded"
        return (f"last gap {g['link']} {g['arrive_gap_s']} s, car timestamps jumped {g['stamp_gap_s']} s "
                f"→ {g['where']}")

    def pose_error(self) -> str | None:
        """位置拿不到時的原因（給錯誤訊息用）。"""
        try:
            self.tf.lookup(self.tf_cfg["map_frame"], self.tf_cfg["base_frame"], self.tf_cfg["max_age_s"])
            return None
        except LookupError as e:
            return str(e)

    def _nearest_place(self, pose: dict | None) -> str | None:
        if pose is None or not self.places:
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

    async def capture_nvblox_points(self, timeout_s: float = 2.5):
        """唯讀抽 1 幀 nvblox 靜態佔據網格並轉為車體局部點雲，回傳 (WallMatcher, pts_base, wcfg)。
        不修改定位、不動車；若 wall_match 停用或無資料會丟 RobotError。"""
        from robot.wall_match import WallMatcher, extract_local_points

        wcfg = (self.cfg.get("relocalization") or {}).get("wall_match") or {}
        if not wcfg.get("enabled", True):
            raise RobotError("wall_match is disabled in perceptor.yaml.")
        map_yaml = wcfg.get("map_yaml")
        if not map_yaml:
            raise RobotError("wall_match.map_yaml is not configured in perceptor.yaml.")

        topic = wcfg.get("grid_topic", "/nvblox_node/static_occupancy_grid")
        await self.ros.subscribe(topic, "nav_msgs/msg/OccupancyGrid", throttle_ms=500, queue_length=1)
        try:
            try:
                grid_msg = await self.ros.wait_message(topic, timeout=timeout_s)
            except asyncio.TimeoutError:
                raise RobotError(f"No message on {topic} within {timeout_s:.1f} s (is nvblox running?).") from None
        finally:
            await self.ros.unsubscribe(topic)

        # 依 OccupancyGrid 的 frame_id（實車為 odom）取當下 frame->base_link TF
        grid_frame = (grid_msg.get("header") or {}).get("frame_id") or self.tf_cfg["odom_frame"]
        try:
            frame_to_base = self.tf.lookup(grid_frame, self.tf_cfg["base_frame"], self.tf_cfg["max_age_s"])
        except LookupError as e:
            raise RobotError(f"Cannot transform {grid_frame} -> {self.tf_cfg['base_frame']}: {e}") from None

        def _extract():
            if self._wall_matcher is None:
                self._wall_matcher = WallMatcher(
                    map_yaml,
                    trunc_dist_m=float(wcfg.get("trunc_dist_m", 0.60)),
                )
            pts = extract_local_points(
                grid_msg,
                frame_to_base,
                occ_threshold=int(wcfg.get("occ_threshold", 50)),
                min_range_m=float(wcfg.get("min_range_m", 0.4)),
                max_range_m=float(wcfg.get("max_range_m", 7.0)),
            )
            return self._wall_matcher, pts

        matcher, pts_base = await asyncio.to_thread(_extract)
        return matcher, pts_base, wcfg

    async def check_wall_alignment(self, timeout_s: float = 5.0):
        """唯讀定位幾何檢查：單次抓取 1 幀 nvblox 靜態佔據網格，與靜態參考地圖牆面比對。
        不移動車子、不觸發 cuVGL、不發送 /initialpose。回傳 robot.wall_match.AlignmentCheck。"""
        from robot.paths import project_path
        from robot.wall_match import append_check_log

        pose = self._pose()
        if pose is None:
            raise RobotError(f"Cannot check wall alignment: no current map->base_link pose ({self.pose_error()}).")

        matcher, pts_base, wcfg = await self.capture_nvblox_points(timeout_s=timeout_s)
        out_dir = project_path(wcfg.get("output_dir", "runs/wall_checks"))
        overlay_path = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}.png"
        health = self.localization_health()
        place = self._nearest_place(pose)

        def _compute():
            chk = matcher.check_alignment(
                pose["x"], pose["y"], pose["yaw"], pts_base, cfg=wcfg, overlay_path=overlay_path
            )
            append_check_log(out_dir, chk, place=place, guard=health.get("why"))
            return chk

        chk = await asyncio.to_thread(_compute)
        self.log.append(f"wall_alignment: {chk.verdict} (hit20={chk.reported.hit_20cm*100:.0f}%, drift={chk.drift_m:.2f}m/{chk.drift_deg:.1f}°)")
        return chk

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

    # ── TF 取樣：累積偏移與最後健康錨點 ─────────────────────────────
    def _on_tf(self, msg: dict) -> None:
        n = len(self.tf.gaps)
        self.tf.update(msg)
        if len(self.tf.gaps) != n:                      # 有新的 TF 空檔：記到檔案，之後可以統計是車上還是網路
            g = self.tf.gaps[-1]
            self.log.append(f"TF gap {g['link']} {g['arrive_gap_s']} s ({g['where']})")
            try:
                d = project_path("runs")
                d.mkdir(parents=True, exist_ok=True)
                with open(d / "tf_gaps.jsonl", "a") as fh:
                    fh.write(json.dumps(g) + "\n")
            except OSError:
                pass
        now = time.monotonic()
        if now - self._last_sample < 0.1:               # 10 Hz 取樣就夠
            return
        self._last_sample = now
        try:
            ax, ay, ayaw = self.tf.lookup(self.tf_cfg["map_frame"], self.tf_cfg["odom_frame"], self.tf_cfg["max_age_s"])
            wx, wy, wyaw = self.tf.lookup(self.tf_cfg["odom_frame"], self.tf_cfg["base_frame"], self.tf_cfg["max_age_s"])
        except LookupError:
            return
        # 快轉時 map->odom 會假轉：guard 把晚 0.2-0.3 s 的 SLAM 位置配上最新的輪子位置（2026-12-02 實車：
        # 快轉 > 0.4 rad/s 時 map->odom 每秒平均變 4.9°、最大 15.8°，九成跟轉向反方向；不轉時 0.1°）
        d = self.health_cfg.get("drift", {})
        if self._last_wheel_yaw is not None and now > self._last_wheel_yaw[0]:
            dyaw = math.atan2(math.sin(wyaw - self._last_wheel_yaw[1]), math.cos(wyaw - self._last_wheel_yaw[1]))
            if abs(dyaw) / (now - self._last_wheel_yaw[0]) > d.get("spin_rate_rad_s", 0.25):
                self._spin_until = now + d.get("settle_s", 1.0)
        self._last_wheel_yaw = (now, wyaw)
        self._anchors.append((now, ax, ay, ayaw, now >= self._spin_until))
        self._wheel.append((now, wx, wy))
        h = self.localization_health()
        if h.get("ok") and not h.get("wheel_only") and not self.freeze_anchors:   # 只靠輪子時不算可信錨點
            self._good.append((now, ax, ay, ayaw))
            self._first_bad = None
            self._wheel_only_logged = False
        elif self._first_bad is None:
            self._first_bad = now

    def drift(self) -> tuple[float, float]:
        """最近 window 秒內，map->odom 的變動讓「車子在地圖上的位置」被移動了多少（m、度）。

        --wheel-odom 時 map->odom 應該幾乎不動；大幅變動代表 SLAM 跟輪子在打架，
        而且 guard 可能是一點一點接受的（每次 < 0.3 m / 15°，reason 一直是 ok）。
        用「同一個輪子位置套上新舊錨點」來比，不直接比 map->odom 的平移：
        odom 原點可能離車子很遠，錨點轉幾度，平移就被放大好幾倍。"""
        d = self.health_cfg.get("drift", {})
        win = d.get("window_s", 5.0)
        now = time.monotonic()
        # 只比「車子沒在快轉、也不是剛轉完」的取樣：快轉時的假轉動不算；真的定位壞了，停下來後差異還在，照樣抓得到
        pts = [a[:4] for a in self._anchors if now - a[0] <= win and (len(a) < 5 or a[4])]
        if len(pts) < 2:
            return 0.0, 0.0
        try:
            wx, wy, wyaw = self.tf.lookup(self.tf_cfg["odom_frame"], self.tf_cfg["base_frame"], 1e9)
        except LookupError:
            return 0.0, 0.0

        def place(ax, ay, ah):
            c, s_ = math.cos(ah), math.sin(ah)
            return ax + c * wx - s_ * wy, ay + s_ * wx + c * wy

        x0, y0 = place(*pts[0][1:])
        h0 = pts[0][3]
        dm = max(math.dist(place(*a[1:]), (x0, y0)) for a in pts)
        dy = max(abs(math.degrees(math.atan2(math.sin(a[3] - h0), math.cos(a[3] - h0)))) for a in pts)
        return dm, dy

    def reset_drift_history(self) -> None:
        """自己套用位置後呼叫：那次 map->odom 的跳動是故意的。
        套用的位置就是我們目前最好的估計，所以把現在的錨點記成可信錨點。否則之後一直不健康時
        （例如 cuVGL 還在背景找），推算位置會沒有錨點可用。"""
        self._anchors.clear()
        self._good.clear()
        self._first_bad = None
        try:
            ax, ay, ayaw = self.tf.lookup(self.tf_cfg["map_frame"], self.tf_cfg["odom_frame"], self.tf_cfg["max_age_s"])
        except LookupError:
            return
        self._good.append((time.monotonic(), ax, ay, ayaw))

    def dead_reckoned_pose(self) -> dict | None:
        """最後一次可信的 map->odom 錨點 ∘ 現在的輪子里程 → 推算的 map 位置。
        錨點取「開始不健康之前再往前 drift 視窗」那一筆，避開已經被慢慢帶偏的部分。"""
        if not self._good:
            return None
        win = self.health_cfg.get("drift", {}).get("window_s", 5.0)
        cutoff = (self._first_bad or time.monotonic()) - win
        older = [g for g in self._good if g[0] <= cutoff]
        t, ax, ay, ayaw = older[-1] if older else self._good[0]
        try:
            wx, wy, wyaw = self.tf.lookup(self.tf_cfg["odom_frame"], self.tf_cfg["base_frame"], 1e9)
        except LookupError:
            return None
        c, s = math.cos(ayaw), math.sin(ayaw)
        x, y = ax + c * wx - s * wy, ay + s * wx + c * wy
        path = [w for w in self._wheel if w[0] >= t]
        dist = sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(path, path[1:]))
        yaw = math.degrees(math.atan2(math.sin(ayaw + wyaw), math.cos(ayaw + wyaw)))
        return {"pose": {"x": x, "y": y, "yaw_deg": yaw}, "wheel_dist_m": dist, "anchor_age_s": time.monotonic() - t}

    # ── 定位健康 ────────────────────────────────────────────────
    # cuVSLAM 在跑、TF 有更新，不代表位置是對的：2026-11-26 SLAM 跳了 94 m 後，
    # planar_map_odom 只靠輪子推算，位置偏了 0.35 m，但 TF 照樣更新。
    # 所以送目標前、行進中都要看 /planar_map_odom/status 的 reason / tilt。
    def _on_health(self, msg: dict) -> None:
        """記住目前這個 reason 從什麼時候開始連續出現（用來判斷短暫狀態持續多久）。"""
        reason = parse_status(msg.get("data", "")).get("reason")
        if self._reason_since is None or self._reason_since[0] != reason:
            self._reason_since = (reason, time.monotonic())

    def localization_health(self) -> dict:
        """回傳 {"ok": bool, "why": str, 以及 status 裡的欄位}。"""
        hc = self.health_cfg
        if not hc.get("enabled", True):
            return {"ok": True, "why": "health check disabled"}
        msg = self.ros.latest(hc["topic"], max_age_s=hc["max_age_s"])
        if msg is None and hc.get("without_guard") == "vslam":
            return self._vslam_only_health(hc)
        if msg is None:
            return {"ok": False, "why": f"no {hc['topic']} message in the last {hc['max_age_s']} s"}
        f = parse_status(msg.get("data", ""))
        problems = []
        if f.get("localized") != "True":
            problems.append(f"localized={f.get('localized')}")
        reason = f.get("reason")
        grace = hc.get("transient_reasons", {}).get(reason)
        slam = []                                     # 只跟 SLAM 有關的問題：guard 已經不收 SLAM，位置靠輪子
        if reason in hc["ok_reasons"]:
            pass
        elif grace is not None:
            since = self._reason_since[1] if self._reason_since and self._reason_since[0] == reason else time.monotonic()
            f["transient_s"] = round(time.monotonic() - since, 1)
            if f["transient_s"] > grace:
                slam.append(f"reason={reason} for {f['transient_s']} s (> {grace} s)")
        else:
            slam.append(f"reason={reason}")
        try:
            if abs(float(f.get("tilt", "nan"))) > hc["max_tilt_deg"]:
                slam.append(f"tilt={f.get('tilt')}°")
        except ValueError:
            slam.append(f"tilt={f.get('tilt')}")
        if slam:
            wheel = self._wheel_only(hc, f, reason) if not problems else None
            if wheel is None or isinstance(wheel, str):
                problems += slam + ([wheel] if wheel else [])
            else:
                f["wheel_only"] = wheel
        dcfg = hc.get("drift")
        if dcfg:
            dm, dy = self.drift()
            f["drift_m"], f["drift_deg"] = round(dm, 2), round(dy, 1)
            if dm > dcfg["max_m"] or dy > dcfg["max_deg"]:
                problems.append(f"map->odom moved {dm:.2f} m / {dy:.0f}° in {dcfg['window_s']:.0f} s "
                                "(SLAM and wheels disagree)")
        self._clear_startup_vgl(f)
        problems += self._vgl_problems()
        if self._needs_human_reloc is not None:
            why_lock, locked_est = self._needs_human_reloc
            try:
                cur_est = int(f.get("pose_estimates", locked_est))
            except (TypeError, ValueError):
                cur_est = locked_est
            if cur_est > locked_est:
                self._needs_human_reloc = None
                self.log.append(f"human relocalize lock cleared (pose_estimates {locked_est} -> {cur_est})")
            else:
                problems.append(f"waiting for human relocalization ({why_lock})")
        f["ok"] = not problems
        if problems:
            f["why"] = ", ".join(problems)
        elif "wheel_only" in f:
            w = f["wheel_only"]
            f["why"] = (f"SLAM rejected (reason={reason}); driving on wheel odometry only: {w['m']:.1f} of "
                        f"{w['max_m']:.1f} m used. Re-localize when convenient")
        else:
            f["why"] = f"{reason} ({f['transient_s']} s, waiting)" if "transient_s" in f else "ok"
        return f

    def _wheel_only(self, hc: dict, f: dict, reason: str) -> dict | str | None:
        """guard 不收 SLAM（jump／tilt）時，地圖位置 = guard 留著的 map->odom ∘ 輪子。輪子短距離夠準
        （2026-12-08 今天三段實車紀錄：走 3 m 後位置誤差中位數 0.14 m、九成 < 0.16 m，方向 < 4°；5 m 九成 0.55 m），
        所以在預算內照樣算健康、可以繼續開，超過才停車要人重新定位。
        回傳 dict（可以只靠輪子）、str（不行的原因）、None（沒開這個功能或這個 reason 不適用）。"""
        w = hc.get("wheel_only")
        if not w or reason not in w.get("reasons", []):
            return None
        now = time.monotonic()
        t0 = self._first_bad if self._first_bad is not None else now
        path = [p for p in self._wheel if p[0] >= t0]
        dist = sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(path, path[1:]))
        try:   # guard（2026-12-08 amr_perceptor_bringup 634bbf3 起）自己算的：從最後一次接受 SLAM 起輪子走了多遠
            dist = max(dist, float(f.get("wheel_only_m", 0.0)))
        except ValueError:
            pass
        age = now - t0
        if dist > w["max_m"]:
            return f"wheel-odometry-only budget used up ({dist:.1f} m > {w['max_m']:.1f} m since SLAM was rejected)"
        if age > w["max_s"]:
            return f"wheel-odometry-only for {age:.0f} s (> {w['max_s']:.0f} s since SLAM was rejected)"
        # guard 在判 jump 之前可能已經一點一點接受了歪掉的 SLAM：留著的 map->odom 跟「出事前的錨點＋輪子」要一致
        dr = self.dead_reckoned_pose()
        try:
            mx, my, myaw = self.tf.lookup(self.tf_cfg["map_frame"], self.tf_cfg["base_frame"], self.tf_cfg["max_age_s"])
        except LookupError:
            return "no map->base_link TF"
        if dr is not None:
            dp = dr["pose"]
            dm = math.dist((mx, my), (dp["x"], dp["y"]))
            dy = abs((math.degrees(myaw) - dp["yaw_deg"] + 180) % 360 - 180)
            if dm > w["max_dr_diff_m"] or dy > w["max_dr_diff_deg"]:
                return (f"the map pose the guard kept is {dm:.2f} m / {dy:.0f}° from the last trusted pose + wheels "
                        "(SLAM was already drifting before it was rejected)")
        if not self._wheel_only_logged:               # 每次 SLAM 被拒只記一次（恢復時在 _sample 清掉）
            self._wheel_only_logged = True
            self.log.append(f"localization: SLAM rejected (reason={reason}); continuing on wheel odometry only "
                            f"for up to {w['max_m']:.1f} m / {w['max_s']:.0f} s")
        return {"m": round(dist, 2), "s": round(age, 1), "max_m": w["max_m"], "reason": reason}

    def _vgl_problems(self) -> list[str]:
        problems = []
        if self.vgl_guard.get("enabled"):
            if self.vgl_searching() and not self._vgl_expected:
                problems.append("cuVGL is still searching in the background (a match would move SLAM "
                                "without any check)")
            if self._vgl_unexpected is not None:
                age = time.monotonic() - self._vgl_unexpected[0]
                problems.append(f"cuVGL published a pose nobody here asked for {age:.0f} s ago "
                                "(SLAM may have been moved without any check)")
        return problems

    def _vslam_only_health(self, hc: dict) -> dict:
        """沒開 guard（不用 --wheel-odom，map→odom→base_link 全由 cuVSLAM 發）時的健康判定（2026-12-02 二樓）：
        cuVSLAM 在追蹤（vo_state == 1）、TF map→base_link 夠新、cuVGL 沒在背景亂動。
        沒有 guard 的跳動／傾斜／輪速比對，SLAM 跳掉時這裡擋不住，只看得到追蹤狀態。"""
        problems = []
        st = self.ros.latest(self.t["vslam_status"], max_age_s=hc["max_age_s"])
        if st is None:
            problems.append(f"no {self.t['vslam_status']} message in the last {hc['max_age_s']} s (cuVSLAM not running)")
        elif st.get("vo_state") != 1:
            problems.append(f"cuVSLAM not tracking (vo_state={st.get('vo_state')})")
        if self._pose() is None:
            # 短暫空檔（車上忙、WiFi）不算定位壞：連續超過 tf_grace_s 才算。Nav2 在車上用自己的 TF，不受影響。
            self._tf_stale_since = self._tf_stale_since or time.monotonic()
            lag = time.monotonic() - self._tf_stale_since
            if lag > hc.get("tf_grace_s", 2.5):
                problems.append(f"robot position not updated for {lag + self.tf_cfg['max_age_s']:.1f} s "
                                f"(position data delayed or stopped: {self.pose_error()}; {self.tf_gap_hint()})")
        else:
            self._tf_stale_since = None
        busy = self.cuvslam_localizing_s()          # vo_state=1 只代表 VO 在追，不代表已經對上地圖
        last = next((e for e in reversed(self._loc_events) if e["end"] is not None), None)
        if busy is not None:
            problems.append(f"cuVSLAM is still localizing on the map ({busy:.0f} s)")
        elif last is not None and not last["ok"]:
            problems.append("cuVSLAM's last map localization failed")
        if (self._vgl_unexpected is not None and last is not None and last["ok"]
                and last["end"] >= self._vgl_unexpected[0]):
            self._vgl_unexpected = None   # 沒有 guard 時 cuVGL→cuVSLAM 就是正常的開機定位；cuVSLAM 說對上了就不算異常
        problems += self._vgl_problems()
        other = [x for x in problems if not x.startswith("robot position not updated")]
        return {"source": "vslam", "ok": not problems, "other_problems": bool(other),
                "why": ", ".join(problems) if problems else "ok (cuVSLAM only, no guard)"}

    async def wait_localization_settled(self, timeout: float | None = None) -> dict:
        """出發前：短暫狀態（settling）就等它恢復；超過寬限或其他不健康狀態就丟 RobotError。"""
        timeout = timeout if timeout is not None else max(self.health_cfg.get("transient_reasons", {}).values(), default=0)
        if self.vgl_guard.get("enabled"):
            # cuVGL 只在搜尋時才發 diagnostics（約每秒一則）。剛連上時沒收到不代表沒在找，先聽一下。
            listen = self.vgl_guard.get("listen_s", 3.0) - (time.monotonic() - getattr(self, "_connected_at", 0.0))
            if listen > 0:
                await asyncio.sleep(listen)
        deadline = time.monotonic() + timeout
        while True:
            h = self.localization_health()
            if not h["ok"]:
                break
            if "transient_s" not in h:
                return h
            if time.monotonic() > deadline:
                break
            await asyncio.sleep(0.25)
        raise RobotError(f"Localization is not healthy ({h['why']}). Do not drive; "
                         "stop and ask a person to re-localize the robot.")

    def check_localization(self) -> None:
        h = self.localization_health()
        if not h["ok"]:
            raise RobotError(f"Localization is not healthy ({h['why']}). Do not drive; "
                             "stop and ask a person to re-localize the robot.")

    async def _go(self, x: float, y: float, yaw_deg: float, label: str) -> None:
        if self.estopped:
            raise RobotError("Emergency stop is engaged. Do not drive; a person must release it in the UI.")
        if not self.cuvslam:
            raise RobotError("Localization not confirmed. Check cuVSLAM before navigating.")
        if not self.nvblox:
            raise RobotError("Obstacle map not confirmed. Check nvblox before navigating.")
        key = (round(x, 1), round(y, 1))
        if self._failures.get(key, 0) >= self.cfg["max_attempts_per_goal"]:
            raise RobotError(f"Navigation to {label} already failed {self._failures[key]} times in this request. "
                             "Do not retry or probe nearby points; stop and report to the operator.")
        if self._goals_sent >= self.cfg["max_goals_per_mission"]:
            raise RobotError(f"Goal limit reached ({self.cfg['max_goals_per_mission']} per mission). "
                             "Stop and report to the operator.")
        await self.wait_localization_settled()
        if not await self.wait_pose():
            raise RobotError(f"Robot position in the map is unknown ({self.pose_error()}). Do not drive; "
                             "ask a person to check localization.")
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
                # Nav2 的 status 列表會保留之前完成的 goal（我們連線前沒看過的也在裡面），
                # 而且順序不保證。我們的 goal 一定是最新送出的，所以挑時間戳記最新的那個。
                new = [s for s in msg["status_list"] if _goal_key(s) not in known]
                if new:
                    my_goal = _goal_key(max(new, key=_goal_stamp))

            # 2. 等結果
            accepted = time.monotonic()
            deadline = accepted + timeout
            abort_n = self.cfg.get("nav_abort_after_plan_failures", 3)
            while True:
                if not self.ros.alive:                # 連線斷了：等不到結果，也取消不了
                    raise RobotError(f"Lost the connection to the robot (rosbridge) on the way to {label}. The goal "
                                     "could not be cancelled, so Nav2 on the robot may still be driving to it; a "
                                     "person must check the robot.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    await self.cancel()
                    raise RobotError(f"Navigation to {label} took longer than {timeout:.0f} s; goal cancelled.")
                # Nav2 規劃不出路時不會放棄，會一直重試到我們逾時（2026-11-27 黃色杯子：43 s 一動不動）。
                # 規劃器連續說找不到路、車子也還沒離開起點，就提早停，把規劃器的原因告訴上層。
                fails = [f for f in self._plan_fails if f[0] >= accepted]
                now = self._pose()
                if (abort_n and len(fails) >= abort_n and start and now
                        and math.dist((start["x"], start["y"]), (now["x"], now["y"])) < 0.2):
                    await self.cancel()
                    self._failures[key] = self.cfg["max_attempts_per_goal"]    # 同一點不要再試
                    self.log.append(f"nav {label}: planner failed {len(fails)} times, cancelled")
                    raise RobotError(f"Nav2 cannot find a path to {label} (planner failed {len(fails)} times: "
                                     f"{fails[-1][1]}). The goal is probably in or too close to an obstacle. "
                                     "Goal cancelled; the robot did not move.")
                h = self.localization_health()
                if not h["ok"]:                       # 行進中定位壞掉：立刻停車
                    await self.cancel()
                    self.log.append(f"nav {label}: stopped, localization {h['why']}")
                    if "position not updated" in h["why"] and not h.get("other_problems"):
                        raise RobotError(f"Stopped on the way to {label}: the robot's position stopped arriving "
                                         f"({h['why']}). This is a data delay, not a wrong localization; goal "
                                         "cancelled for safety. Trying again is fine; no re-localization needed.")
                    raise RobotError(f"Stopped on the way to {label}: localization became unhealthy "
                                     f"({h['why']}). Goal cancelled; ask a person to re-localize.")
                try:
                    msg = await asyncio.wait_for(updates.get(), min(remaining, 0.5))
                except asyncio.TimeoutError:
                    continue
                code = next((s["status"] for s in msg["status_list"] if _goal_key(s) == my_goal), None)
                if code in _TERMINAL:
                    break
        except asyncio.CancelledError:
            # Ctrl-C 或上層取消：程式要結束了，但 Nav2 不知道，會繼續開到目的地。先取消目標再離開。
            self.log.append(f"nav {label}: interrupted, cancelling goal")
            try:
                await asyncio.wait_for(self.cancel(), 3.0)
            except Exception:
                pass
            raise
        finally:
            self.ros.unstream(status_topic, updates)

        if code != 4:
            self._failures[key] = self._failures.get(key, 0) + 1
            self.log.append(f"nav {label}: {_STATUS_NAMES[code]}")
            hint = (" The path may be blocked or the goal is in an obstacle (check nvblox costmap)."
                    if code == 6 else " Someone cancelled it.")
            raise RobotError(f"Navigation to {label} ended with {_STATUS_NAMES[code]}.{hint}")
        # 到達後等一筆比「到達」還新的 odom→base_link，之後 localization() / place 才不會讀到舊值
        arrived_at = time.monotonic()
        while time.monotonic() - arrived_at < 1.0:
            t = self.tf.link_time(self.tf_cfg["base_frame"])
            if t is not None and t > arrived_at:
                break
            await asyncio.sleep(0.02)
        self.log.append(f"arrived {label}")

    # ── 原地轉向（給重新定位擺頭用）────────────────────────────
    async def spin(self, angle_deg: float) -> None:
        """原地轉 angle_deg 度（正值向左／逆時針）。走 Nav2 的 /spin：它會用 local costmap
        和車身做碰撞檢查，會撞就中止。不自己發 /cmd_vel。"""
        if self.estopped:
            raise RobotError("Emergency stop is engaged. Do not drive; a person must release it in the UI.")
        sc = self.cfg.get("relocalization", {}).get("scan", {})
        lim = sc.get("max_abs_deg", 90)
        if abs(angle_deg) > lim:
            raise RobotError(f"Spin of {angle_deg:.0f}° refused: limit is ±{lim}° per spin.")
        st = self.ros.latest(self.t["nav_status"], max_age_s=1e9)
        if st and any(g["status"] in (1, 2, 3) for g in st["status_list"]):
            raise RobotError("Spin refused: a navigation goal is active.")
        allow = sc.get("spin_time_allowance_s", 10)
        r = await self._motion_action(
            self.t["spin_action"], "nav2_msgs/action/Spin",
            {"target_yaw": math.radians(angle_deg), "time_allowance": {"sec": int(allow), "nanosec": 0}},
            timeout=allow + 5)
        self.log.append(f"spin {angle_deg:+.0f}° -> status {r['status']}")
        if r["status"] != 4:
            raise RobotError(f"Spin {angle_deg:+.0f}° did not complete (status {r['status']}): "
                             "Nav2 stops a spin that would collide, so this direction is blocked.")

    async def shift(self, distance_m: float) -> None:
        """直線前進（正）或後退（負）distance_m 公尺。走 Nav2 的 /drive_on_heading 與 /backup，
        它們用 local costmap 和車身做碰撞檢查，會撞就中止。給重新定位「換個視角」用。"""
        if self.estopped:
            raise RobotError("Emergency stop is engaged. Do not drive; a person must release it in the UI.")
        ag = self.cfg.get("relocalization", {}).get("agent", {})
        lim = ag.get("max_shift_m", 0.3)
        if abs(distance_m) > lim + 1e-6:
            raise RobotError(f"Shift of {distance_m:.2f} m refused: limit is ±{lim} m per shift.")
        st = self.ros.latest(self.t["nav_status"], max_age_s=1e9)
        if st and any(g["status"] in (1, 2, 3) for g in st["status_list"]):
            raise RobotError("Shift refused: a navigation goal is active.")
        speed = ag.get("shift_speed_mps", 0.1)
        allow = int(abs(distance_m) / speed + 5)
        fwd = distance_m > 0
        r = await self._motion_action(
            self.t["drive_on_heading_action"] if fwd else self.t["backup_action"],
            "nav2_msgs/action/DriveOnHeading" if fwd else "nav2_msgs/action/BackUp",
            {"target": {"x": abs(distance_m), "y": 0.0, "z": 0.0}, "speed": speed,
             "time_allowance": {"sec": allow, "nanosec": 0}},
            timeout=allow + 5)
        self.log.append(f"shift {distance_m:+.2f} m -> status {r['status']}")
        if r["status"] != 4:
            raise RobotError(f"Shift {distance_m:+.2f} m did not complete (status {r['status']}): "
                             "Nav2 stops a move that would collide, so this direction is blocked.")

    async def _motion_action(self, action: str, action_type: str, args: dict, timeout: float) -> dict:
        """會動車的 Nav2 action（spin、drive_on_heading、backup）。被取消（操作員說停、Ctrl-C）時，除了 rosbridge 的
        cancel_action_goal，再呼叫一次這個 action 的 cancel_goal 服務（跟 E-STOP 走同一條路），車才會停。
        以前只取消 Python 這邊，Nav2 會把這次轉向／直走做完（2026-12-07）。"""
        try:
            return await self.ros.send_action_goal(action, action_type, args, timeout)
        except asyncio.CancelledError:
            self.log.append(f"{action}: interrupted, cancelling")
            try:
                await asyncio.wait_for(self._cancel_action(action), 3.0)
            except Exception:
                pass
            raise

    async def _cancel_action(self, action: str) -> None:
        """取消這個 action 的所有目標（goal_id 全 0 + stamp 0 = 全部）。"""
        await self.ros.call_service(f"{action}/_action/cancel_goal", "action_msgs/srv/CancelGoal",
                                    {"goal_info": {"goal_id": {"uuid": [0] * 16}, "stamp": {"sec": 0, "nanosec": 0}}})

    def camera_names(self) -> list[str]:
        """車上的相機（perceptor.yaml cameras，由左到右：left、front、right）；舊設定檔沒有就只有 front。"""
        return list(self.cfg.get("cameras") or {"front": None})

    def camera_profile(self, which: str | None = None) -> dict:
        """which：None = 預設那顆（camera_profile）；front / left / right（cameras）或 camera_profiles 的名字。"""
        if which is None:
            return self.cfg["camera"]
        profiles = self.cfg.get("camera_profiles") or {}
        name = (self.cfg.get("cameras") or {}).get(which, which)
        if name not in profiles:
            raise RobotError(f"Unknown camera {which!r}; cameras: {self.camera_names()}.")
        return {**profiles[name], "profile": name}

    async def snapshot(self, path: str | Path, timeout: float = 5.0, camera: str | None = None) -> Path:
        """存一張彩色畫面（compressed，WiFi 上比較輕），給 VLM 看。camera：None = 預設那顆，或 front / left / right。"""
        cam = self.camera_profile(camera)
        topic = cam["color_image"]
        await self.ros.subscribe(topic, "sensor_msgs/msg/CompressedImage", throttle_ms=500)
        try:
            msg = await self.ros.wait_message(topic, timeout)
        except asyncio.TimeoutError as e:
            raise RobotError(f"No camera image on {topic} within {timeout:.0f} s.") from e
        finally:
            await self.ros.unsubscribe(topic)
        data = msg["data"]
        raw = base64.b64decode(data) if isinstance(data, str) else bytes(data)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return path

    def new_mission(self) -> None:
        """agent 每處理一句新的指令就呼叫：重新計算「每次任務最多幾個目標」和「同一個目標失敗幾次」。
        失敗次數只在同一句話裡算（擋模型一段一段試探）；下一句話可以再試（2026-12-04 Jordan：以前保留到
        UI server 重開，車子移開、Nav2 重開後「回家」還是一直被擋）。"""
        self._goals_sent = 0
        self._failures.clear()

    # ── 相機安裝位置（/tf_static，完整 3D）────────────────────────
    def _on_tf_static(self, msg: dict) -> None:
        self.tf.update(msg, static=True)
        for tf in msg.get("transforms", []):
            self._static3d[tf["child_frame_id"].lstrip("/")] = (tf["header"]["frame_id"].lstrip("/"), tf["transform"])

    def static_transform(self, target: str, source: str) -> dict | None:
        """target → source 的 3D 靜態 TF（geometry_msgs/Transform 格式）；沿 /tf_static 的 parent 往上組。
        TfBuffer 只有平面，相機往下傾的角度會被丟掉，所以相機安裝位置要用這個。找不到回 None。"""
        from robot.geometry import _quat_mul, _rotate
        t, q = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)
        frame = source
        for _ in range(20):
            if frame == target:
                return {"translation": dict(zip("xyz", t)), "rotation": dict(zip("xyzw", q))}
            link = self._static3d.get(frame)
            if link is None:
                return None
            parent, tr = link
            pt, pr = tr["translation"], tr["rotation"]
            pq = (pr["x"], pr["y"], pr["z"], pr["w"])
            rx, ry, rz = _rotate(t, pq)                 # parent←frame ∘ frame←source
            t, q = (pt["x"] + rx, pt["y"] + ry, pt["z"] + rz), _quat_mul(pq, q)
            frame = parent
        return None

    async def capture_rgbd(self, out_dir: str | Path, timeout: float = 8.0, camera: str | None = None) -> dict:
        """車子停著時拍一組：彩色 JPEG、深度圖、兩者的 CameraInfo，以及拍照當下車子在 map 的位置。

        深度圖沒壓縮（1280x720 16-bit 約 1.8 MB），只在這裡訂閱一下，拿到一張就取消。
        拍照前後都讀一次位置，差太多代表車子在動（或定位在跳），這組不能用。
        回傳 {"color_path", "depth": {"data", "width", "height", "scale"}, "color_info", "depth_info",
              "robot": {x, y, yaw(度)}}；depth["data"] 是 array（每列 width 個值，乘 scale = 公尺）。"""
        import array
        cam = self.camera_profile(camera)               # None = 預設那顆；front / left / right
        p0 = self._pose() if await self.wait_pose() else None
        if p0 is None:
            raise RobotError(f"Robot position in the map is unknown ({self.pose_error()}).")
        compressed_depth = cam["depth_image"].endswith("/compressedDepth")
        subs = [(cam["color_image"], "sensor_msgs/msg/CompressedImage", 0),
                (cam["depth_image"], "sensor_msgs/msg/CompressedImage" if compressed_depth else "sensor_msgs/msg/Image",
                 1000),
                (cam["color_info"], "sensor_msgs/msg/CameraInfo", 1000),
                (cam["depth_info"], "sensor_msgs/msg/CameraInfo", 1000)]
        waits = [asyncio.create_task(self.ros.wait_message(t, timeout)) for t, _, _ in subs]
        await asyncio.sleep(0)                          # 先登記等待，再訂閱，才不會漏掉第一則
        for t, typ, thr in subs:
            await self.ros.subscribe(t, typ, throttle_ms=thr)
        try:
            color, depth, cinfo, dinfo = await asyncio.gather(*waits)
        except asyncio.TimeoutError as e:
            missing = [t for (t, _, _), w in zip(subs, waits) if not w.done() or w.exception()]
            raise RobotError(f"No camera data on {missing} within {timeout:.0f} s.") from e
        finally:
            for w in waits:
                w.cancel()
            for t, _, _ in subs:
                await self.ros.unsubscribe(t)
        # 用比最後一張影像還新的 TF 再讀一次位置，才看得到拍照期間有沒有動
        got = time.monotonic()
        while time.monotonic() - got < 1.0:
            lt = self.tf.link_time(self.tf_cfg["base_frame"])
            if lt is not None and lt > got:
                break
            await asyncio.sleep(0.02)
        p1 = self._pose()
        if p1 is None or math.dist((p0["x"], p0["y"]), (p1["x"], p1["y"])) > 0.03 \
                or abs((p1["yaw"] - p0["yaw"] + 180) % 360 - 180) > 1.0:
            raise RobotError("The robot moved (or its pose jumped) while taking the picture; "
                             "it must stand still for object localization.")

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
        if camera:
            stamp += f"_{camera}"                       # 左右相機的照片看檔名就知道是哪顆
        data = color["data"]
        color_path = out / f"{stamp}_color.jpg"
        color_path.write_bytes(base64.b64decode(data) if isinstance(data, str) else bytes(data))

        if compressed_depth:
            arr, w, h, scale = decode_compressed_depth(depth)
        else:
            enc = depth["encoding"].upper()
            raw = depth["data"]
            raw = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
            if enc in ("16UC1", "MONO16"):
                arr, scale = array.array("H"), 0.001           # 公釐
            elif enc == "32FC1":
                arr, scale = array.array("f"), 1.0             # 公尺
            else:
                raise RobotError(f"Unsupported depth encoding {depth['encoding']!r}.")
            arr.frombytes(raw[: len(raw) // arr.itemsize * arr.itemsize])
            if depth.get("is_bigendian"):
                arr.byteswap()
            w, h = depth["width"], depth["height"]
        if len(arr) < w * h:
            raise RobotError(f"Depth image is truncated ({len(arr)} of {w * h} pixels).")
        # 深度和相機參數也存下來：之後可以不用車子、離線重跑框和換算（robot.object_nav.load_capture）
        (out / f"{stamp}_depth.bin").write_bytes(arr.tobytes())
        (out / f"{stamp}_rgbd.json").write_text(json.dumps({
            "color": color_path.name, "depth": f"{stamp}_depth.bin", "typecode": arr.typecode, "width": w,
            "height": h, "scale": scale, "color_info": cinfo, "depth_info": dinfo, "robot": p1,
            "camera": cam.get("profile")}))
        return {"color_path": color_path, "depth": {"data": arr, "width": w, "height": h, "scale": scale},
                "color_info": cinfo, "depth_info": dinfo, "robot": p1, "camera": cam.get("profile")}

    # ── 停車點檢查（object_nav 用；只讀，不開車）────────────────────
    async def costmap(self, timeout: float = 5.0) -> dict:
        """Nav2 global costmap（nav_msgs/OccupancyGrid，靜態地圖 + nvblox + inflation）。
        訊息約 1 MB，所以要用時才訂閱一則，拿到就退訂。"""
        topic = self.t.get("global_costmap", "/global_costmap/costmap")
        await self.ros.subscribe(topic, "nav_msgs/msg/OccupancyGrid")
        try:
            return await self.ros.wait_message(topic, timeout)
        except (asyncio.TimeoutError, RobotError) as e:
            raise RobotError(f"No global costmap on {topic} within {timeout:.0f} s.") from e
        finally:
            await self.ros.unsubscribe(topic)

    async def plan_ok(self, x: float, y: float, yaw_deg: float, timeout: float = 10.0) -> tuple[bool, str]:
        """請 Nav2 規劃器從目前位置算一條到 (x, y, yaw) 的路，只算不開。回傳 (算得出來, 原因)。"""
        goal = {"header": {"frame_id": self.cfg["frame_id"], "stamp": {"sec": 0, "nanosec": 0}},
                "pose": {"position": {"x": float(x), "y": float(y), "z": 0.0},
                         "orientation": yaw_to_quaternion(yaw_deg)}}
        try:
            r = await self.ros.send_action_goal(
                self.t.get("compute_path_action", "/compute_path_to_pose"), "nav2_msgs/action/ComputePathToPose",
                {"goal": goal, "planner_id": "", "use_start": False}, timeout=timeout)
        except RobotError as e:
            return False, str(e)
        n = len(((r.get("values") or {}).get("path") or {}).get("poses") or [])
        if r["status"] == 4 and n > 0:
            return True, f"path with {n} poses"
        return False, f"planner status {r['status']}"

    # ── 跟隨人：車上的 person_follower 節點（car/nooa_follow）做偵測、編號、安全規則；這裡只送指令 ──
    async def _follow_topics(self) -> dict:
        f = self.cfg["follow"]
        await self.ros.subscribe(f["status_topic"], "std_msgs/msg/String")
        await self.ros.subscribe(f["people_topic"], "std_msgs/msg/String")
        return f

    async def _wake_follower(self, ttl_s: float = 25.0) -> None:
        """喚醒車上 lazy_sensing 模式的 person_follower + yolo_ros（舊版／假車收到 wake 會直接忽略）。"""
        f = self.cfg["follow"]
        try:
            await self.ros.publish(f["cmd_topic"], "std_msgs/msg/String",
                                   {"data": json.dumps({"cmd": "wake", "ttl_s": ttl_s})})
        except Exception:
            pass

    async def people(self, timeout: float = 3.5) -> dict:
        """車上看到的人：{"robot": {...}, "people": [{"id", "x", "y", "dist_m", "bearing_deg", "seen_s_ago"}]}。"""
        f = await self._follow_topics()
        await self._wake_follower()
        deadline = time.monotonic() + timeout
        msg = self.ros.latest(f["people_topic"], max_age_s=1.5)
        while True:
            if msg is None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise RobotError(f"No {f['people_topic']} message in {timeout:.0f} s: the person tracker on the "
                                     "robot (person_follower + yolo_ros) is not running. Ask a person to start it.")
                try:
                    msg = await self.ros.wait_message(f["people_topic"], rem)
                except asyncio.TimeoutError:
                    raise RobotError(f"No {f['people_topic']} message in {timeout:.0f} s: the person tracker on the "
                                     "robot (person_follower + yolo_ros) is not running. Ask a person to start it.")
            data = json.loads(msg["data"])
            # 若車上 person_follower 剛從休眠被喚醒，等 0.8 s 讓 YOLO 跑出第一批偵測再回傳
            if "sensing" in data and (not data["sensing"] or float(data.get("sensing_age_s", 0.0)) < 0.8):
                if time.monotonic() < deadline:
                    msg = None
                    continue
            return data

    async def yolo_boxes(self, timeout: float = 5.0) -> dict:
        """車上 YOLO 最新一張的 2D 框：{"stamp", "width", "height", "boxes": [{"id", "label", "score", "x1".."y2", "dist_m"}]}。"""
        f = self.cfg["follow"]
        topic = f.get("boxes_topic", "/follow_person/boxes")
        await self.ros.subscribe(topic, "std_msgs/msg/String")
        t_wake = time.monotonic()
        # 判斷車上目前是不是剛從休眠醒來：若是就等喚醒後的新框，不拿休眠前的舊空框
        pmsg = self.ros.latest(f["people_topic"], max_age_s=3.0)
        was_sleeping = False
        if pmsg is not None:
            try:
                was_sleeping = json.loads(pmsg["data"]).get("sensing") is False
            except Exception:
                pass
        await self._wake_follower()
        msg = None if was_sleeping else self.ros.latest(topic, max_age_s=1.0)
        if msg is None:
            deadline = t_wake + timeout
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise RobotError(f"No {topic} message in {timeout:.0f} s: person_follower on the robot is not "
                                     "publishing YOLO boxes (old version or not running), or the link to the robot "
                                     "is congested. Ask a person to check.")
                try:
                    msg = await self.ros.wait_message(topic, rem)
                except asyncio.TimeoutError:
                    raise RobotError(f"No {topic} message in {timeout:.0f} s: person_follower on the robot is not "
                                     "publishing YOLO boxes (old version or not running), or the link to the robot "
                                     "is congested. Ask a person to check.")
                # 若剛喚醒且收到的是休眠清空的空框，多等 0.8 s 看有沒有第一張真框進來
                if was_sleeping and not json.loads(msg["data"]).get("boxes") and time.monotonic() - t_wake < 1.2:
                    continue
                break
        return json.loads(msg["data"])

    async def follow_person(self, person_id: int, max_s: float | None = None, standoff_m: float | None = None,
                            on_status=None) -> dict:
        """跟著 person_id 走，直到車上說結束（跟丟、時間到、被要求停…），回傳最後的狀態。
        中途被取消（操作員說停、Ctrl-C）→ 送 stop 再往上丟。跟隨中定位不健康、車上沒回應 → 送 stop、丟 RobotError。"""
        from robot.follow_core import TERMINAL
        if self.estopped:
            raise RobotError("Emergency stop is engaged. Do not drive; a person must release it in the UI.")
        if not self.cuvslam:
            raise RobotError("Localization not confirmed. Check cuVSLAM before following.")
        if not self.nvblox:
            raise RobotError("Obstacle map not confirmed. Check nvblox before following.")
        if self._goals_sent >= self.cfg["max_goals_per_mission"]:
            raise RobotError(f"Goal limit reached ({self.cfg['max_goals_per_mission']} per mission). "
                             "Stop and report to the operator.")
        await self.wait_localization_settled()
        if not await self.wait_pose():
            raise RobotError(f"Robot position in the map is unknown ({self.pose_error()}). Do not drive.")
        await self._require_node("follower")
        f = await self._follow_topics()
        self._goals_sent += 1
        req = __import__("uuid").uuid4().hex[:8]
        q = self.ros.stream(f["status_topic"])

        async def send(d: dict) -> None:
            await self.ros.publish(f["cmd_topic"], "std_msgs/msg/String", {"data": json.dumps({**d, "req": req})})

        last, t_rx = None, time.monotonic()
        try:
            cmd = {"cmd": "follow", "id": int(person_id)}
            if max_s:
                cmd["max_s"] = float(max_s)
            if standoff_m:
                cmd["standoff_m"] = float(standoff_m)
            await send(cmd)
            self.log.append(f"follow person {person_id}")
            next_ka = time.monotonic() + f["keepalive_s"]
            while True:
                now = time.monotonic()
                if now >= next_ka:
                    await send({"cmd": "keepalive"})
                    next_ka = now + f["keepalive_s"]
                h = self.localization_health()
                if not h["ok"]:
                    await send({"cmd": "stop"})
                    raise RobotError(f"Stopped following: localization is not healthy ({h['why']}). "
                                     "Ask a person to re-localize the robot.")
                try:
                    msg = await asyncio.wait_for(q.get(), 0.2)
                except asyncio.TimeoutError:
                    msg = None
                if msg is not None:
                    s = json.loads(msg["data"])
                    if s.get("req") == req:
                        last, t_rx = s, time.monotonic()
                        if on_status:
                            on_status(s)
                        if s["state"] in TERMINAL:
                            return s
                limit = f["start_timeout_s"] if last is None else f["status_timeout_s"]
                if time.monotonic() - t_rx > limit:
                    await send({"cmd": "stop"})
                    raise RobotError(f"The person follower on the robot did not answer for {limit:.0f} s; "
                                     "sent stop. Ask a person to check the robot.")
        except asyncio.CancelledError:
            await send({"cmd": "stop"})                  # 操作員說停 / Ctrl-C：車上取消 Nav2 任務
            self.log.append("follow stopped (cancelled)")
            raise
        finally:
            self.ros.unstream(f["status_topic"], q)

    async def estop(self, hold_s: float = 1.5) -> list[str]:
        """緊急停止（網頁 UI 的 E-STOP）：鎖住不准再動，同時
        1. 連發零速度到 /cmd_vel（20 Hz，hold_s 秒），蓋過還在路上的速度指令；
        2. 叫車上跟隨節點停；3. 取消所有 Nav2 目標（導航、跟隨的行為樹、原地轉、直走、後退）。
        每一步各自有逾時，一步失敗不影響其他步。回傳做了／失敗的項目。
        這是軟體急停（經 WiFi／rosbridge）；車上實體急停按鈕才是最後一道。"""
        self.estopped = True
        out: list[str] = []
        zero = {"linear": {"x": 0.0, "y": 0.0, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": 0.0}}
        cmd_vel = self.t.get("cmd_vel", "/cmd_vel")

        async def hold_zero():
            end = time.monotonic() + hold_s
            while time.monotonic() < end:
                await self.ros.publish(cmd_vel, "geometry_msgs/msg/Twist", zero)
                await asyncio.sleep(0.05)
            return f"zero {cmd_vel} for {hold_s:.1f} s"

        async def follower_stop():
            f = self.cfg["follow"]
            await self.ros.publish(f["cmd_topic"], "std_msgs/msg/String",
                                   {"data": json.dumps({"cmd": "stop", "req": "estop"})})
            return "follower stop sent"

        async def cancel(action: str):
            await self._cancel_action(action)
            return f"cancelled {action}"

        actions = ["/navigate_to_pose", self.t["spin_action"], self.t.get("drive_on_heading_action"),
                   self.t.get("backup_action")]
        jobs = [hold_zero(), follower_stop()] + [cancel(a) for a in actions if a]
        res = await asyncio.gather(*(asyncio.wait_for(j, hold_s + 2.0) for j in jobs), return_exceptions=True)
        for r in res:
            if isinstance(r, str):
                out.append(r)
            elif "service not found" in str(r) or "does not exist" in str(r):
                out.append(f"skipped ({r})")          # 這個 action 沒在跑：沒有東西要取消
            else:
                out.append(f"FAILED {type(r).__name__}: {r}")
        self.log.append("ESTOP: " + "; ".join(out))
        return out

    def estop_release(self) -> None:
        self.estopped = False
        self.log.append("ESTOP released")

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


def parse_status(text: str) -> dict:
    """解析 planar_map_odom/status：'source=wheel localized=True ... tilt=0.6 reason=ok' → dict。
    counts={...} 裡面的 'tilt': 數字 沒有等號，不會被抓到。"""
    import re
    return {k: v for k, v in re.findall(r"(?:^|\s)(\w+)=([^\s{(]+)", text)}


def _goal_stamp(status: dict) -> tuple[int, int]:
    st = status["goal_info"].get("stamp", {})
    return st.get("sec", 0), st.get("nanosec", 0)


def _goal_key(status: dict) -> tuple:
    return tuple(status["goal_info"]["goal_id"]["uuid"])

"""車上的 person_follower 節點：yolo_ros 的人 → map 位置 → Nav2 跟隨行為樹。

⚠ 還沒在車上跑過（2026-11-29 AMR 連不上）。邏輯都在 follow_core.py（Mac 上有測試），這裡只是 ROS 外殼。

輸入（depth_source = zed，預設，2026-12-01）
  /yolo/tracking          yolo_msgs/DetectionArray   yolo_ros 的 2D 框＋編號（BoT-SORT）
  /zed_48131268/zed_node/depth/depth_registered      ZED 原始深度（32FC1 公尺，跟彩色對齊）＋ camera_info
      → follow_core.legs_point：只用框裡腳那塊的深度 → optical → base_link（TF）→ map
      為什麼不用 yolo_ros 的 detect_3d_node：實測它讓延遲從 0.2 s 變 0.8 s、只剩 6 Hz（Python 轉整張 9 MB 深度）。
      這裡只在有人時取一小塊，yolo_ros 可以 use_3d:=False（start_yolo.sh zed）。
  （depth_source = yolo3d：舊做法，/yolo/detections_3d，target_frame = base_link）
  /planar_map_odom/status std_msgs/String            定位健康（"reason=ok localized=True ..."）
  /follow_person/cmd      std_msgs/String（JSON）    Mac 的 agent 送：
      {"cmd": "follow", "req": "ab12", "id": 1, "max_s": 180, "standoff_m": 2.0}
      {"cmd": "keepalive", "req": "ab12"}            每秒一次；超過 keepalive_timeout_s 沒收到就停
      {"cmd": "stop", "req": "ab12"}
  TF map → base_link
輸出
  /follow_person/people   std_msgs/String（JSON）    看到的人（map 位置、距離、方向），2 Hz
  /follow_person/boxes    std_msgs/String（JSON）    每張 YOLO 結果的 2D 框（給網頁 UI 畫，經 rosbridge）：
      {"stamp", "width", "height", "boxes": [{"id", "label", "score", "x1", "y1", "x2", "y2", "dist_m"}]}
  /follow_person/status   std_msgs/String（JSON）    跟隨狀態，2 Hz＋狀態改變時
  /goal_update            geometry_msgs/PoseStamped  Nav2 GoalUpdater 讀的目標
  /speed_limit            nav2_msgs/SpeedLimit       跟隨時限速，結束時解除
  navigate_to_pose        action：開始時送一次（behavior_tree = follow_person_v3.xml），結束時取消

為什麼用 JSON String：Mac 經 rosbridge 讀寫，rosbridge 那邊不用裝 yolo_msgs 或自訂訊息。

為什麼自己把 base_link 轉到 map：yolo_ros 4.7.1 查 TF 用最新的時間（rclpy.time.Time()），
車子轉彎時人的 map 位置會偏；這裡用影像的時間戳查 map → base_link。
"""
from __future__ import annotations

import json
import math
import os
import time

import rclpy
import numpy as np
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from nav2_msgs.action import NavigateToPose
from nav2_msgs.msg import SpeedLimit
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener
from yolo_msgs.msg import DetectionArray

from follow_core import DEFAULTS, FollowController, Person, base_to_map, legs_point, people_report

OK_REASONS = ("ok", "localized", "settled")
SPEED_FILE = "/tmp/nooa_follow_speed_saved.json"   # 跟隨中調高了 Nav2 速度：原本的值（還原用）


def _yaw(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def _parse_status(text: str) -> dict:
    return dict(kv.split("=", 1) for kv in text.split() if "=" in kv)


class PersonFollower(Node):
    def __init__(self):
        super().__init__("person_follower")
        p = self.declare_parameter
        self.map_frame = p("map_frame", "map").value
        self.base_frame = p("base_frame", "base_link").value
        self.person_class = p("person_class", "person").value
        # bt_navigator 跑在 Perceptor container 裡，要用「它」看得到的路徑：
        # 車上 ~/workspaces/isaac_ros-dev/nooa_follow_bt/ = Perceptor 裡的 /workspaces/isaac_ros-dev/nooa_follow_bt/
        self.bt_xml = p("behavior_tree", "/workspaces/isaac_ros-dev/nooa_follow_bt/follow_person_v3.xml").value
        self.health_settling_s = p("health_settling_s", 8.0).value
        # 沒開 guard 時（2F 不加 --wheel-odom，沒有 /planar_map_odom/status）：這裡只要求拿得到 map 位置（TF），
        # 定位健康由 Mac 端 agent 檢查（cuVSLAM 狀態，跟隨中每 0.2 s 一次，不健康就送 stop）。
        # guard 有發過狀態、又斷了 3 s → 照舊停（guard 掛了）。2026-12-03
        self.allow_no_guard = p("allow_no_guard", True).value
        cfg = {k: p(k, v).value for k, v in DEFAULTS.items() if v is not None}
        b = p("bounds", [0.0, 0.0, 0.0, 0.0]).value             # x_min, x_max, y_min, y_max；全 0 = 不限
        if any(b):
            cfg["bounds"] = dict(zip(("x_min", "x_max", "y_min", "y_max"), b))
        self.ctrl = FollowController(cfg)
        self.people: dict[int, Person] = {}

        self.tf = Buffer(cache_time=Duration(seconds=10))
        TransformListener(self.tf, self)
        self.depth_source = p("depth_source", "zed").value
        # 2026-12-09：按需喚醒（lazy_sensing=True 時平時不訂 1920x1200 深度與 YOLO，0% CPU；收到 wake/follow 才訂）
        self.lazy_sensing = bool(p("lazy_sensing", True).value)
        self.idle_sleep_s = float(p("idle_sleep_s", 20.0).value)
        self._sensing = False
        self._sensing_since = 0.0
        self._wake_until = 0.0
        self._depth_sub = None
        self._depth_info_sub = None
        self._tracking_sub = None
        self._det3d_sub = None
        self.zed_ns = p("zed_ns", "/zed_48131268/zed_node").value
        self.tracking_topic = p("tracking_topic", "/yolo/tracking").value
        self.detections_topic = p("detections_topic", "/yolo/detections_3d").value
        if self.depth_source == "zed":
            self.depth_msgs: list = []                               # 最近幾張深度（對時間戳用）
            self.depth_k = None
            self._cam_tf = {}
            self._depth_info_sub = self.create_subscription(
                CameraInfo, self.zed_ns + "/depth/depth_registered/camera_info", self.on_depth_info,
                qos_profile_sensor_data)
        self.create_subscription(String, p("health_topic", "/planar_map_odom/status").value, self.on_health, 10)
        self.create_subscription(String, "/follow_person/cmd", self.on_cmd, 10)
        self.pub_people = self.create_publisher(String, "/follow_person/people", 10)
        self.pub_boxes = self.create_publisher(String, "/follow_person/boxes", 10)
        self.pub_yolo_active = self.create_publisher(Bool, "/follow_person/yolo_active", 10)
        self.image_size = tuple(p("image_size", [1920, 1200]).value)   # 彩色影像大小（框的像素座標）
        self.pub_status = self.create_publisher(String, "/follow_person/status", 10)
        self.pub_goal = self.create_publisher(PoseStamped, p("goal_update_topic", "/goal_update").value, 10)
        self.pub_speed = self.create_publisher(SpeedLimit, p("speed_limit_topic", "/speed_limit").value, 10)
        self.nav = ActionClient(self, NavigateToPose, p("navigate_action", "navigate_to_pose").value)
        # 跟隨時調高 Nav2 的速度上限，結束時還原（2026-12-09：三相機模式下先保守 0.5 m/s，避免移動過快 cuVSLAM 掉幀）
        self.follow_max_speed = p("follow_max_speed", 0.5).value
        if not self.lazy_sensing:
            self._set_sensing(True)
        else:
            self.pub_yolo_active.publish(Bool(data=False))
            self.get_logger().info(f"person_follower: lazy_sensing=True (idle sleep {self.idle_sleep_s:.0f}s); waiting for wake/follow")
        self._speed_saved = None
        self.cli_ctrl_set = self.create_client(SetParameters, "/controller_server/set_parameters")
        self.cli_ctrl_get = self.create_client(GetParameters, "/controller_server/get_parameters")
        self.cli_vs_set = self.create_client(SetParameters, "/velocity_smoother/set_parameters")
        self.cli_vs_get = self.create_client(GetParameters, "/velocity_smoother/get_parameters")
        try:                                                     # 上次跟隨中被砍掉：把速度上限還原
            with open(SPEED_FILE) as f:
                d = json.load(f)
            self._speed_saved = (d["vx_max"], d["max_velocity"])
            self.create_timer(2.0, self._restore_once)
        except (OSError, ValueError, KeyError):
            pass
        self.nav_handle = None
        self._nav_pending = False
        self._health_at = 0.0
        self.health = (False, "no localization status yet")
        self._settling_since = None
        self._last_state = None
        self.create_timer(0.1, self.tick)
        self.create_timer(0.5, self.report)

    # ── 時間：全部用 ROS 時間（影像時間戳也是），秒 ──
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def robot_pose(self, stamp: Time | None = None):
        try:
            t = self.tf.lookup_transform(self.map_frame, self.base_frame, stamp or Time(),
                                         timeout=Duration(seconds=0.05))
        except TransformException:
            return None
        tr = t.transform
        return tr.translation.x, tr.translation.y, _yaw(tr.rotation)

    # ── 輸入 ─────────────────────────────────────────────────────
    def on_detections(self, msg: DetectionArray):
        stamp = Time.from_msg(msg.header.stamp)
        robot = self.robot_pose(stamp)                         # 拍照當下車子在哪
        if robot is None:
            return
        t = stamp.nanoseconds * 1e-9
        for d in msg.detections:
            if d.class_name != self.person_class or not d.id.isdigit():
                continue
            if d.bbox3d.frame_id and d.bbox3d.frame_id != self.base_frame:
                self.get_logger().warn(f"detections_3d frame {d.bbox3d.frame_id} != {self.base_frame}; "
                                       "set yolo_ros target_frame to base_link", throttle_duration_sec=10)
                continue
            c = d.bbox3d.center.position
            if not math.isfinite(c.x) or c.x <= 0:
                continue
            x, y = base_to_map(c.x, c.y, robot)
            self.people[int(d.id)] = Person(int(d.id), x, y, t)
        old = t - 30.0
        self.people = {i: q for i, q in self.people.items() if q.t > old}

    # ── ZED 深度 → 人的位置（depth_source = zed）──
    def on_depth(self, msg: Image):
        self.depth_msgs = (self.depth_msgs + [msg])[-4:]          # 不解碼，有人時才取一小塊

    def on_depth_info(self, msg: CameraInfo):
        self.depth_k = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])
        if self._depth_info_sub is not None:
            self.destroy_subscription(self._depth_info_sub)
            self._depth_info_sub = None

    def _set_sensing(self, active: bool) -> None:
        if active == self._sensing:
            self.pub_yolo_active.publish(Bool(data=active))
            return
        self._sensing = active
        if active:
            self._sensing_since = time.monotonic()
            if self.depth_source == "zed":
                if self._depth_sub is None:
                    self._depth_sub = self.create_subscription(
                        Image, self.zed_ns + "/depth/depth_registered", self.on_depth, qos_profile_sensor_data)
                if self._tracking_sub is None:
                    self._tracking_sub = self.create_subscription(
                        DetectionArray, self.tracking_topic, self.on_tracking, 10)
            else:
                if self._det3d_sub is None:
                    self._det3d_sub = self.create_subscription(
                        DetectionArray, self.detections_topic, self.on_detections, 10)
            self.pub_yolo_active.publish(Bool(data=True))
            self.get_logger().info("person_follower: sensing ACTIVE (subscribed depth + YOLO)")
        else:
            if self._depth_sub is not None:
                self.destroy_subscription(self._depth_sub)
                self._depth_sub = None
            if self._tracking_sub is not None:
                self.destroy_subscription(self._tracking_sub)
                self._tracking_sub = None
            if self._det3d_sub is not None:
                self.destroy_subscription(self._det3d_sub)
                self._det3d_sub = None
            if hasattr(self, "depth_msgs"):
                self.depth_msgs.clear()
            self.people.clear()
            self.pub_yolo_active.publish(Bool(data=False))
            self.pub_boxes.publish(String(data=json.dumps({
                "stamp": self.now(), "width": self.image_size[0], "height": self.image_size[1], "boxes": []})))
            self.get_logger().info("person_follower: sensing IDLE (unsubscribed depth + YOLO)")

    def _depth_for(self, stamp_ns: int):
        if not self.depth_msgs:
            return None
        m = min(self.depth_msgs, key=lambda d: abs(Time.from_msg(d.header.stamp).nanoseconds - stamp_ns))
        if abs(Time.from_msg(m.header.stamp).nanoseconds - stamp_ns) > 0.15e9:
            return None
        if m.encoding == "32FC1":
            arr = np.frombuffer(m.data, dtype=np.float32)
        elif m.encoding == "16UC1":
            arr = np.frombuffer(m.data, dtype=np.uint16).astype(np.float32) / 1000.0
        else:
            self.get_logger().warn(f"depth encoding {m.encoding} not supported", throttle_duration_sec=10)
            return None
        return m, arr.reshape(m.height, m.step // (4 if m.encoding == "32FC1" else 2))[:, :m.width]

    def _optical_to_base(self, frame: str):
        """相機 optical → base_link（靜態，查一次記住）：回傳 (旋轉矩陣, 平移)。"""
        if frame not in self._cam_tf:
            try:
                t = self.tf.lookup_transform(self.base_frame, frame, Time(), timeout=Duration(seconds=0.05))
            except TransformException:
                return None
            q, tr = t.transform.rotation, t.transform.translation
            x, y, z, w = q.x, q.y, q.z, q.w
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            self._cam_tf[frame] = (R, np.array([tr.x, tr.y, tr.z]))
        return self._cam_tf[frame]

    def _publish_boxes(self, msg: DetectionArray, dist: dict) -> None:
        bs = []
        for d in msg.detections:
            c, sz = d.bbox.center.position, d.bbox.size
            bs.append({"id": d.id, "label": d.class_name, "score": round(d.score, 2),
                       "x1": round(c.x - sz.x / 2), "y1": round(c.y - sz.y / 2),
                       "x2": round(c.x + sz.x / 2), "y2": round(c.y + sz.y / 2), "dist_m": dist.get(d.id)})
        st = msg.header.stamp
        self.pub_boxes.publish(String(data=json.dumps({
            "stamp": st.sec + st.nanosec * 1e-9, "width": self.image_size[0], "height": self.image_size[1],
            "boxes": bs})))

    def on_tracking(self, msg: DetectionArray):
        ps = [d for d in msg.detections if d.class_name == self.person_class and d.id.isdigit()]
        dist: dict = {}
        try:
            self._on_tracking(msg, ps, dist)
        finally:
            self._publish_boxes(msg, dist)                       # 沒人也發（UI 才會清掉舊框）

    def _on_tracking(self, msg: DetectionArray, ps: list, dist: dict):
        if not ps or self.depth_k is None:
            return
        stamp = Time.from_msg(msg.header.stamp)
        got = self._depth_for(stamp.nanoseconds)
        robot = self.robot_pose(stamp)
        if got is None or robot is None:
            return
        dmsg, depth = got
        cam = self._optical_to_base(dmsg.header.frame_id)
        if cam is None:
            return
        R, T = cam
        t = stamp.nanoseconds * 1e-9
        for d in ps:
            c, sz = d.bbox.center.position, d.bbox.size
            pt = legs_point(depth, (c.x - sz.x / 2, c.y - sz.y / 2, c.x + sz.x / 2, c.y + sz.y / 2), self.depth_k)
            if pt is None:
                continue
            bx, by, _ = R @ np.array(pt) + T
            if bx <= 0:
                continue
            dist[d.id] = round(math.hypot(float(bx), float(by)), 2)
            x, y = base_to_map(float(bx), float(by), robot)
            self.people[int(d.id)] = Person(int(d.id), x, y, t)
        old = t - 30.0
        self.people = {i: q for i, q in self.people.items() if q.t > old}

    def on_health(self, msg: String):
        f = _parse_status(msg.data)
        reason = f.get("reason")
        if f.get("localized") != "True":
            self.health = (False, f"localized={f.get('localized')}")
        elif reason in OK_REASONS:
            self.health, self._settling_since = (True, "ok"), None
        elif reason == "settling":
            self._settling_since = self._settling_since or time.monotonic()
            s = time.monotonic() - self._settling_since
            self.health = (s <= self.health_settling_s, f"settling for {s:.1f} s")
        else:
            self.health = (False, f"reason={reason}")
        self._health_at = time.monotonic()

    def on_cmd(self, msg: String):
        try:
            c = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        now = self.now()
        if c.get("cmd") == "wake":
            ttl = float(c.get("ttl_s", self.idle_sleep_s))
            self._wake_until = max(self._wake_until, time.monotonic() + max(5.0, min(ttl, 300.0)))
            self._set_sensing(True)
            return
        if c.get("cmd") == "sleep":
            if not self.ctrl.active and self.lazy_sensing:
                self._wake_until = 0.0
                self._set_sensing(False)
            return
        if c.get("cmd") == "keepalive":
            self._wake_until = max(self._wake_until, time.monotonic() + self.idle_sleep_s)
            self.ctrl.keepalive(now, c.get("req"))
        elif c.get("cmd") == "stop":
            self.finish(self.ctrl.stop())
        elif c.get("cmd") == "follow":
            self._wake_until = max(self._wake_until, time.monotonic() + self.idle_sleep_s)
            self._set_sensing(True)
            if self.ctrl.active:
                self.finish(self.ctrl.stop("replaced by a new follow command"))
            robot = self.robot_pose()
            if robot is None:
                self.ctrl.req = c.get("req")
                self.finish(self.ctrl._end("not_found", "robot position in the map is unknown (no TF)"))
                return
            tk = self.ctrl.start(now, c.get("req"), int(c["id"]), self.people, robot,
                                 c.get("max_s"), c.get("standoff_m"))
            if not tk.done:
                self.raise_speed()
                self.speed(self.ctrl.cfg["speed_limit_mps"])
                self.nav_handle = None
                self._nav_pending = True
            self.report()

    # ── 每 0.1 s ────────────────────────────────────────────────
    def tick(self):
        if not self.ctrl.active:
            if self.lazy_sensing and self._sensing and time.monotonic() > self._wake_until:
                self._set_sensing(False)
            return
        robot = self.robot_pose()
        if robot is None:
            self.finish(self.ctrl._end("localization", "robot position in the map is unknown (no TF)"))
            return
        stale = time.monotonic() - getattr(self, "_health_at", 0.0) > 3.0
        if stale and self.allow_no_guard and getattr(self, "_health_at", 0.0) == 0.0:
            ok, why = True, "no guard on this robot (TF only; the agent checks cuVSLAM)"
        else:
            ok, why = (False, "no localization status for 3 s") if stale else self.health
        tk = self.ctrl.step(self.now(), robot, self.people, ok, why)
        if tk.done:
            self.finish(tk)
            return
        if tk.goal is not None:
            ps = PoseStamped()
            ps.header.frame_id = self.map_frame
            ps.header.stamp = self.get_clock().now().to_msg()
            ps.pose.position.x, ps.pose.position.y = tk.goal.x, tk.goal.y
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(tk.goal.yaw / 2), math.cos(tk.goal.yaw / 2)
            if getattr(self, "_nav_pending", False):
                self.start_nav(ps)
            self.pub_goal.publish(ps)
        if self.ctrl.state != self._last_state:
            self.report()

    # ── Nav2 ─────────────────────────────────────────────────────
    def start_nav(self, first: PoseStamped):
        self._nav_pending = False
        if not self.nav.wait_for_server(timeout_sec=1.0):
            self.finish(self.ctrl.nav_failed("navigate_to_pose action server not available"))
            return
        goal = NavigateToPose.Goal()
        goal.pose, goal.behavior_tree = first, self.bt_xml
        req = self.ctrl.req
        fut = self.nav.send_goal_async(goal)

        def accepted(f):
            h = f.result()
            if req != self.ctrl.req:
                h.cancel_goal_async()
                return
            if not h.accepted:
                self.finish(self.ctrl.nav_failed("Nav2 rejected the follow goal"))
                return
            self.nav_handle = h
            h.get_result_async().add_done_callback(lambda r: self.on_nav_result(req, r))
        fut.add_done_callback(accepted)

    def on_nav_result(self, req, fut):
        if req == self.ctrl.req and self.ctrl.active:          # 跟隨行為樹不會自己成功，結束 = 出錯
            self.finish(self.ctrl.nav_failed(f"navigate_to_pose ended with status {fut.result().status}"))

    # ── 跟隨時的速度上限 ──
    @staticmethod
    def _dbl(name, v):
        return Parameter(name=name, value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(v)))

    @staticmethod
    def _dbl_arr(name, v):
        return Parameter(name=name, value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE_ARRAY,
                                                         double_array_value=[float(x) for x in v]))

    def raise_speed(self):
        if not self.follow_max_speed or self._speed_saved is not None:
            return
        if not (self.cli_ctrl_get.service_is_ready() and self.cli_vs_get.service_is_ready()):
            self.get_logger().warn("Nav2 parameter services not ready; following at the normal speed limit")
            return
        f1 = self.cli_ctrl_get.call_async(GetParameters.Request(names=["FollowPath.vx_max"]))
        f2 = self.cli_vs_get.call_async(GetParameters.Request(names=["max_velocity"]))

        def got(_):
            if not (f1.done() and f2.done()) or self._speed_saved is not None:
                return
            try:
                vx = f1.result().values[0].double_value
                mv = list(f2.result().values[0].double_array_value)
            except Exception as e:                               # 讀不到就不調
                self.get_logger().warn(f"could not read Nav2 speed params: {e!r}")
                return
            if vx <= 0 or len(mv) != 3:
                return
            self._speed_saved = (vx, mv)
            try:                                                 # 節點被砍掉也還原得回來（下次啟動時）
                with open(SPEED_FILE, "w") as f:
                    json.dump({"vx_max": vx, "max_velocity": mv}, f)
            except OSError:
                pass
            v = max(vx, self.follow_max_speed)
            self.cli_ctrl_set.call_async(SetParameters.Request(parameters=[self._dbl("FollowPath.vx_max", v)]))
            self.cli_vs_set.call_async(SetParameters.Request(parameters=[self._dbl_arr("max_velocity", [v, mv[1], mv[2]])]))
            self.get_logger().info(f"follow: Nav2 speed limit {vx} -> {v} m/s (restored when following ends)")
        f1.add_done_callback(got)
        f2.add_done_callback(got)

    def _restore_once(self):
        if self._speed_saved is not None and not self.ctrl.active and self.cli_ctrl_set.service_is_ready():
            self.get_logger().warn("restoring the Nav2 speed limit left raised by a previous run")
            self.restore_speed()

    def restore_speed(self):
        if self._speed_saved is None:
            return
        vx, mv = self._speed_saved
        self._speed_saved = None
        try:
            os.remove(SPEED_FILE)
        except OSError:
            pass
        self.cli_ctrl_set.call_async(SetParameters.Request(parameters=[self._dbl("FollowPath.vx_max", vx)]))
        self.cli_vs_set.call_async(SetParameters.Request(parameters=[self._dbl_arr("max_velocity", mv)]))
        self.get_logger().info(f"follow: Nav2 speed limit restored to {vx} m/s")

    def finish(self, tk):
        self.restore_speed()
        if self.nav_handle is not None:
            self.nav_handle.cancel_goal_async()
            self.nav_handle = None
        self._nav_pending = False
        self.speed(0.0)
        if tk.reason:
            self.get_logger().info(f"follow ended: {tk.state}: {tk.reason}")
        self.report()

    def speed(self, mps: float):
        m = SpeedLimit()
        m.header.stamp = self.get_clock().now().to_msg()
        m.percentage, m.speed_limit = False, float(mps)        # 0 = 不限速
        self.pub_speed.publish(m)

    # ── 給 Mac ───────────────────────────────────────────────────
    def report(self):
        now = self.now()
        self._last_state = self.ctrl.state
        self.pub_yolo_active.publish(Bool(data=self._sensing))
        self.pub_status.publish(String(data=json.dumps(self.ctrl.status(now))))
        robot = self.robot_pose()
        if robot is not None:
            rep = people_report(now, robot, self.people, self.ctrl.cfg["lost_timeout_s"])
            rep["sensing"] = self._sensing
            rep["sensing_age_s"] = round(time.monotonic() - self._sensing_since, 2) if self._sensing else 0.0
            self.pub_people.publish(String(data=json.dumps(rep)))


def main():
    rclpy.init()
    node = PersonFollower()
    try:
        rclpy.spin(node)
    finally:
        if node.ctrl.active:
            node.finish(node.ctrl.stop("person_follower shutting down"))
        try:                                                     # 讓還原速度的請求送出去
            end = time.monotonic() + 1.5
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.1)
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

"""車上的 person_follower 節點：yolo_ros 的人 → map 位置 → Nav2 跟隨行為樹。

⚠ 還沒在車上跑過（2026-11-29 AMR 連不上）。邏輯都在 follow_core.py（Mac 上有測試），這裡只是 ROS 外殼。

輸入
  /yolo/detections_3d     yolo_msgs/DetectionArray   yolo_ros（tracking + 3D，target_frame = base_link）
  /planar_map_odom/status std_msgs/String            定位健康（"reason=ok localized=True ..."）
  /follow_person/cmd      std_msgs/String（JSON）    Mac 的 agent 送：
      {"cmd": "follow", "req": "ab12", "id": 1, "max_s": 180, "standoff_m": 2.0}
      {"cmd": "keepalive", "req": "ab12"}            每秒一次；超過 keepalive_timeout_s 沒收到就停
      {"cmd": "stop", "req": "ab12"}
  TF map → base_link
輸出
  /follow_person/people   std_msgs/String（JSON）    看到的人（map 位置、距離、方向），2 Hz
  /follow_person/status   std_msgs/String（JSON）    跟隨狀態，2 Hz＋狀態改變時
  /goal_update            geometry_msgs/PoseStamped  Nav2 GoalUpdater 讀的目標
  /speed_limit            nav2_msgs/SpeedLimit       跟隨時限速，結束時解除
  navigate_to_pose        action：開始時送一次（behavior_tree = follow_person_v2.xml），結束時取消

為什麼用 JSON String：Mac 經 rosbridge 讀寫，rosbridge 那邊不用裝 yolo_msgs 或自訂訊息。

為什麼自己把 base_link 轉到 map：yolo_ros 4.7.1 查 TF 用最新的時間（rclpy.time.Time()），
車子轉彎時人的 map 位置會偏；這裡用影像的時間戳查 map → base_link。
"""
from __future__ import annotations

import json
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav2_msgs.msg import SpeedLimit
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from yolo_msgs.msg import DetectionArray

from follow_core import DEFAULTS, FollowController, Person, base_to_map, people_report

OK_REASONS = ("ok", "localized", "settled")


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
        self.bt_xml = p("behavior_tree", "/workspaces/isaac_ros-dev/nooa_follow_bt/follow_person_v2.xml").value
        self.health_settling_s = p("health_settling_s", 8.0).value
        cfg = {k: p(k, v).value for k, v in DEFAULTS.items() if v is not None}
        b = p("bounds", [0.0, 0.0, 0.0, 0.0]).value             # x_min, x_max, y_min, y_max；全 0 = 不限
        if any(b):
            cfg["bounds"] = dict(zip(("x_min", "x_max", "y_min", "y_max"), b))
        self.ctrl = FollowController(cfg)
        self.people: dict[int, Person] = {}

        self.tf = Buffer(cache_time=Duration(seconds=10))
        TransformListener(self.tf, self)
        self.create_subscription(DetectionArray, p("detections_topic", "/yolo/detections_3d").value,
                                 self.on_detections, 10)
        self.create_subscription(String, p("health_topic", "/planar_map_odom/status").value, self.on_health, 10)
        self.create_subscription(String, "/follow_person/cmd", self.on_cmd, 10)
        self.pub_people = self.create_publisher(String, "/follow_person/people", 10)
        self.pub_status = self.create_publisher(String, "/follow_person/status", 10)
        self.pub_goal = self.create_publisher(PoseStamped, p("goal_update_topic", "/goal_update").value, 10)
        self.pub_speed = self.create_publisher(SpeedLimit, p("speed_limit_topic", "/speed_limit").value, 10)
        self.nav = ActionClient(self, NavigateToPose, p("navigate_action", "navigate_to_pose").value)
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
        if c.get("cmd") == "keepalive":
            self.ctrl.keepalive(now, c.get("req"))
        elif c.get("cmd") == "stop":
            self.finish(self.ctrl.stop())
        elif c.get("cmd") == "follow":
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
                self.speed(self.ctrl.cfg["speed_limit_mps"])
                self.nav_handle = None
                self._nav_pending = True
            self.report()

    # ── 每 0.1 s ────────────────────────────────────────────────
    def tick(self):
        if not self.ctrl.active:
            return
        robot = self.robot_pose()
        if robot is None:
            self.finish(self.ctrl._end("localization", "robot position in the map is unknown (no TF)"))
            return
        stale = time.monotonic() - getattr(self, "_health_at", 0.0) > 3.0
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

    def finish(self, tk):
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
        self.pub_status.publish(String(data=json.dumps(self.ctrl.status(now))))
        robot = self.robot_pose()
        if robot is not None:
            rep = people_report(now, robot, self.people, self.ctrl.cfg["lost_timeout_s"])
            self.pub_people.publish(String(data=json.dumps(rep)))


def main():
    rclpy.init()
    node = PersonFollower()
    try:
        rclpy.spin(node)
    finally:
        if node.ctrl.active:
            node.finish(node.ctrl.stop("person_follower shutting down"))
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

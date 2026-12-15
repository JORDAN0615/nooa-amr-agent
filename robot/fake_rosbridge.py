"""假的 rosbridge 伺服器：在本機模擬 Perceptor，讓 Ros2Backend 不用真機就能測。

模擬內容：
  - /visual_slam/status：vo_state=1（或 tracking=False 時 0）
  - /tf：map→odom（固定偏移，模擬 planar_map_odom）+ odom→base_link（模擬輪速計），組起來才是真實位置
  - /goal_pose：收到就建立一個 Nav2 goal，status ACCEPTED → EXECUTING → SUCCEEDED
    x > 15 的目標模擬「路徑被擋」→ ABORTED
  - /navigate_to_pose/_action/cancel_goal：取消執行中的 goal
  - /rosapi/nodes：回傳 node 清單
  - 定位誤差：真實位置（x, y, yaw）跟「報出去的 map 位置」可以不同（self.err），用來模擬定位跑掉
  - /visual_localization/trigger_localization：模擬 cuVGL，回 /visual_localization/pose、
    /rosout「Successfully localized」，並像 guard 一樣直接把 map 位置改成 VGL 的結果
  - /initialpose：把 map 位置設成收到的值（guard 的 Pose estimate）
  - /odom：輪子里程（含速度，給「是否靜止」用）
  - /map：靜態地圖（像 map_server 一樣 latched：一訂閱就送一則），四面牆 + self.obstacles
  - /plan：導航中每 0.3 s 發一條從車子到目標的直線路線；跟真的 Nav2 一樣，結束時不會發空路線清掉
  - 跟隨人（車上 person_follower 節點的替身，用同一份 robot/follow_core.py）：
    self.people = {編號: (map x, y)} 就是「追蹤器看到的人」；/follow_person/cmd 收指令，
    車子往 follow_core 算出的目標開，發 /follow_person/status、/follow_person/people

執行：uv run python -m robot.fake_rosbridge   （ws://localhost:9090）
"""
from __future__ import annotations

import asyncio
import json
import math
import time
import os
import uuid as uuidlib

import websockets

from robot.follow_core import FollowController, Person, people_report


ZED = "zed_48131268"          # 前方 ZED X 的 namespace（假車也發它的 topic）
ZED_LEFT, ZED_RIGHT = "zed_46097869", "zed_46029629"   # 左右 ZED X：彩色、深度（跟前方同一張）、CameraInfo、安裝位置

class FakePerceptor:
    def __init__(self, drive_speed: float = 5.0, tracking: bool = True, nodes=None):
        self.x, self.y, self.yaw = 0.0, 0.0, 0.0
        self.speed = drive_speed            # 模擬速度（m/s），測試時開快一點
        self.tracking = tracking
        self.nodes = nodes if nodes is not None else ["/nvblox_node", "/bt_navigator", "/visual_slam_node",
                                                      "/person_follower"]
        self.goals: dict[tuple, int] = {}   # uuid -> status
        # global costmap：map 座標的長方形障礙物 (x1, y1, x2, y2)；costmap 會往外加 inscribed 一圈（值 99）
        self.obstacles: list[tuple[float, float, float, float]] = []
        self.costmap_origin, self.costmap_res, self.costmap_size = (-6.0, -11.0), 0.1, (280, 220)
        self.costmap_alive = True
        self.map_origin, self.map_res, self.map_size = (-8.0, -8.0), 0.1, (240, 180)   # /map：24 m x 18 m
        self.plans: list[list[tuple[float, float]]] = []   # 發出去的 /plan
        self.path_checks: list[tuple[float, float]] = []   # /compute_path_to_pose 問過的點
        self.unreachable: list[tuple[float, float, float, float]] = []   # 空的但規劃不到（例如被圍住）
        self.stamps: dict[tuple, int] = {}  # uuid -> 接受時間（秒，遞增）
        self._clock = 1000
        self.clients: dict = {}             # ws -> set(subscribed topics)
        self.received: list[tuple[str, dict]] = []
        self.map_to_odom = (1.0, 0.5, math.radians(30))   # 故意不是 0：只看 odom 會算錯位置
        self.tf_alive = True
        self.health = {"reason": "ok", "tilt": 0.4, "localized": "True"}   # /planar_map_odom/status
        self.pose_estimates = 0             # 收到幾次 /initialpose（跟真車 planar_map_odom 同步）
        self.health_alive = True
        self.err = (0.0, 0.0, 0.0)          # 報出去的 map 位置 = err ∘ 真實位置（yaw 單位：弧度）
        self.v = 0.0                        # 目前線速度（/odom twist）
        self.vgl_offsets = [(0.0, 0.0, 0.0)]   # 每次觸發 VGL 回答的位置 = 真實位置 + offset（m, m, 度），依序循環
        self.vgl_count = 0
        self.vgl_respond = True
        self.vgl_slam_log = True
        self.cuvslam_offset = (0.03, 0.0)   # cuVSLAM 重新定位結果跟 VGL 的差
        self.cuvslam_delay_s = 0.3          # cuVSLAM 定位要多久
        self.cuvslam_hang_on_interrupt = True   # 定位途中被 set_slam_pose 打斷就永遠卡住（真車 16:38 的情況）
        self.cuvslam_responsive = True      # False：收到提示也不開始（模擬連上之前就卡住）
        self.cuvslam_busy = False
        self.cuvslam_hung = False
        self._cv_queue: list = []
        self._cv_worker = None
        self._cv_interrupted = False
        # 跟真的 cuVGL 一樣：觸發後一直找，找到才停，沒有停止的方法；找的時候在 /diagnostics 發 Yes
        self.vgl_delay_s = 0.5              # 觸發後幾秒配對成功（vgl_respond=False 時永遠找不到）
        self.vgl_searching = False
        self._vgl_t0 = 0.0
        self.vgl_match_if = lambda fake: True   # 什麼條件下配對得到（例如只有某些朝向特徵夠多）
        self.vgl_stamp_lag_s = 0.0          # 結果的影像時間戳比現在早多少（模擬用轉動中拍的影像算出、晚到的結果）
        # Nav2 /spin
        self.w = 0.0                        # 目前角速度（rad/s，/odom twist）
        self.spin_rate_dps = 180.0          # 測試用，轉快一點
        self.spin_blocked_if = lambda target_yaw_deg: False   # 轉到這個朝向會撞 → 中止（不轉）
        self.spins: list[float] = []        # 收到的 /spin 角度（度）
        self.shift_blocked_if = lambda distance_m: False      # Nav2 /drive_on_heading、/backup 會撞 → 中止
        self.shift_speed_mps = 1.0          # 測試用，走快一點（真車 0.1 m/s）
        self.shifts: list[float] = []       # 收到的直線移動（m，正值前進）
        self.action_cancels: list[tuple[str, str]] = []   # 收到的取消：("op", goal id) 或 ("service", action)
        self._running_actions: dict[str, str] = {}       # 還在跑的 spin／直走／後退：goal id -> action
        self._cancelled_ids: set[str] = set()
        self.image_jpeg = b"\xff\xd8\xff\xe0fakejpeg\xff\xd9"
        self.side_jpeg: dict[str, bytes | None] = {"left": None, "right": None}   # None = 跟前方同一張
        self.max_depth_subs = 0                     # 同時訂閱幾張深度圖（最多）：object_nav 要一顆一顆拍
        self.side_static_tf = True                  # False = 左右相機不發 /tf_static（真車經 rosbridge 收不到）
        # 深度相機（Orbbec 的縮小版，640x360）：彩色和深度內參不同、左右差 2.4 cm，跟真車一樣沒對齊
        self.cam_w, self.cam_h = 640, 360
        self.color_k = (306.0, 306.0, 318.5, 181.8)      # fx, fy, cx, cy
        self.depth_k = (311.7, 311.7, 317.5, 180.25)
        self.color_mount = (0.249, -0.024, 0.101)
        self.depth_mount = (0.249, 0.0, 0.101)
        self.depth_moving = False                        # True：拍照時讓車子動一下（測「動了就不算」）
        self.set_depth(lambda u, v: 2000)
        # 跟隨人
        self.people: dict[int, tuple[float, float]] = {}
        self.follow = FollowController()
        self.follower_alive = True          # False：車上節點當掉（不回狀態）
        self.follow_cmds: list[dict] = []
        self.follow_goals: list = []        # 發到 /goal_update 的目標
        self._follow_goal = None
        self._follow_state = None

    # ── 跟隨人 ──
    def _people_now(self) -> dict:
        now = time.monotonic()
        return {i: Person(i, x, y, now) for i, (x, y) in self.people.items()}

    def on_follow_cmd(self, c: dict) -> None:
        self.follow_cmds.append(c)
        if not self.follower_alive:
            return
        now = time.monotonic()
        if c["cmd"] == "follow":
            self.follow.stop("replaced by a new follow command")
            self._follow_goal = None
            self.follow.start(now, c["req"], c["id"], self._people_now(), self.reported_pose(),
                              c.get("max_s"), c.get("standoff_m"))
        elif c["cmd"] == "keepalive":
            self.follow.keepalive(now, c["req"])
        elif c["cmd"] == "stop" and c.get("req") == self.follow.req:
            self.follow.stop()
        asyncio.create_task(self.broadcast("/follow_person/status", {"data": json.dumps(self.follow.status(now))}))

    async def follow_tick(self) -> None:
        now = time.monotonic()
        ok = self.health["reason"] == "ok" and self.health["localized"] == "True"
        tk = self.follow.step(now, self.reported_pose(), self._people_now(), ok, self.health["reason"])
        if tk.goal is not None:
            self.follow_goals.append(tk.goal)
            self._follow_goal = tk.goal
        if self.follow.active and self._follow_goal is not None:   # 模擬 Nav2 跟隨行為樹：往最新的目標開
            g = self._follow_goal
            d = math.dist((self.x, self.y), (g.x, g.y))
            step = min(d, self.speed * 0.1)
            if d > 1e-6:
                self.x += (g.x - self.x) / d * step
                self.y += (g.y - self.y) / d * step
            self.v = step / 0.1
            self.yaw = math.degrees(g.yaw)
        elif self._follow_goal is not None:
            self._follow_goal, self.v = None, 0.0
        if self.follow.state != self._follow_state or self._tick % 5 == 0:
            self._follow_state = self.follow.state
            await self.broadcast("/follow_person/status", {"data": json.dumps(self.follow.status(now))})
        if self._tick % 5 == 0:
            rep = people_report(now, self.reported_pose(), self._people_now(), 3.0)
            await self.broadcast("/follow_person/people", {"data": json.dumps(rep)})

    def set_depth(self, fn) -> None:
        """fn(u, v) -> 深度（公釐，0 = 沒有值），u, v 是深度圖的像素。"""
        import array
        a = array.array("H", (int(fn(u, v)) for v in range(self.cam_h) for u in range(self.cam_w)))
        self.depth_b64 = __import__("base64").b64encode(a.tobytes()).decode()
        # 前方 ZED 的替身：同一張深度（公尺），用 compressedDepth（32FC1 量化 PNG）發；0 = 沒有值
        import numpy as np
        from robot.ros2_backend import encode_compressed_depth
        m = np.frombuffer(a.tobytes(), dtype=np.uint16).reshape(self.cam_h, self.cam_w).astype(np.float32) / 1000
        m[m == 0] = np.nan
        self.zed_depth_msg = encode_compressed_depth(m)

    def _camera_info(self, k) -> dict:
        fx, fy, cx, cy = k
        return {"header": {"stamp": _now_stamp()}, "width": self.cam_w, "height": self.cam_h,
                "k": [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]}

    async def broadcast(self, topic: str, msg: dict) -> None:
        for ws, topics in list(self.clients.items()):
            if topic in topics:
                try:
                    await ws.send(json.dumps({"op": "publish", "topic": topic, "msg": msg}))
                except websockets.ConnectionClosed:
                    pass

    def odom_to_base(self) -> tuple[float, float, float]:
        """odom→base_link = (map→odom)^-1 ∘ map→base_link。"""
        ox, oy, oyaw = self.map_to_odom
        dx, dy = self.x - ox, self.y - oy
        c, s = math.cos(-oyaw), math.sin(-oyaw)
        return c * dx - s * dy, s * dx + c * dy, math.radians(self.yaw) - oyaw

    # ── 定位誤差模型 ──
    def true_pose(self) -> tuple[float, float, float]:
        return self.x, self.y, math.radians(self.yaw)

    def reported_pose(self) -> tuple[float, float, float]:
        return _compose(self.err, self.true_pose())

    def set_reported(self, x: float, y: float, yaw_rad: float) -> None:
        self.err = _compose((x, y, yaw_rad), _inverse(self.true_pose()))

    async def start_drift(self, total_deg: float, seconds: float) -> None:
        """模擬 VO 少算轉角：報出去的朝向慢慢偏掉，位置不跳（guard 每次只看到很小的差）。"""
        steps = int(seconds / 0.1)
        for _ in range(steps):
            x, y, h = self.reported_pose()
            self.set_reported(x, y, h + math.radians(total_deg) / steps)
            await asyncio.sleep(0.1)

    async def vgl_diag(self, searching: bool) -> None:
        await self.broadcast("/diagnostics", {"status": [{
            "name": "Visual Global Localization Diagnostics", "level": 0 if not searching else 1,
            "values": [{"key": "trigger_next_localization", "value": "Yes" if searching else "No"},
                       {"key": "localization_execution_time", "value": "0.1"}]}]})

    def trigger_vgl(self) -> None:
        self._vgl_t0 = time.monotonic()     # 真的 cuVGL 每次觸發只是把旗標設成 true；這裡用最後一次觸發的時間
        if not self.vgl_searching:
            self.vgl_searching = True
            asyncio.create_task(self._vgl_search())

    async def _vgl_search(self) -> None:
        while True:
            await asyncio.sleep(0.25)
            if (self.vgl_respond and time.monotonic() - self._vgl_t0 >= self.vgl_delay_s
                    and self.vgl_match_if(self)):
                break
            await self.vgl_diag(True)
        self.vgl_searching = False
        await self.answer_vgl()
        await self.vgl_diag(False)

    async def answer_vgl(self) -> None:
        dx, dy, dyaw = self.vgl_offsets[self.vgl_count % len(self.vgl_offsets)]
        self.vgl_count += 1
        x, y, h = self.x + dx, self.y + dy, math.radians(self.yaw + dyaw)
        await self.broadcast("/visual_localization/pose", {"header": {"frame_id": "map", "stamp": _now_stamp(-self.vgl_stamp_lag_s)}, "pose": {"pose": {
            "position": {"x": x, "y": y, "z": 0.0},
            "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(h / 2), "w": math.cos(h / 2)}}}})
        self.set_reported(x, y, h)          # guard 在 rebase 視窗內直接接受 → 位置被改掉
        # 真的 launch 把 /visual_localization/pose 接到 cuVSLAM 的 initial_pose：它排隊、一次處理一個
        self._cv_queue.append((x, y))
        if not self._cv_worker or self._cv_worker.done():
            self._cv_worker = asyncio.create_task(self._cuvslam_worker())

    async def _cuvslam_worker(self) -> None:
        """模擬 visual_slam_node 的 CallbackInitialPose：future.get() 沒有逾時。
        定位途中收到 set_slam_pose（我們送 /initialpose）時，cuvslam_hang_on_interrupt=True 就永遠卡住。"""
        while self._cv_queue:
            if not self.cuvslam_responsive:
                await asyncio.sleep(0.1)
                continue
            x, y = self._cv_queue.pop(0)
            self.cuvslam_busy, self._cv_interrupted = True, False
            await self.broadcast("/rosout", {"name": "visual_slam_node", "msg":
                f"Trying to localize in map '/maps/cuvslam_map' around [{x:.6f}, {y:.6f}, 0.000000]"})
            t_end = time.monotonic() + self.cuvslam_delay_s
            while time.monotonic() < t_end:
                await asyncio.sleep(0.05)
            if self._cv_interrupted and self.cuvslam_hang_on_interrupt:
                self.cuvslam_hung = True
                while True:                  # 跟真車一樣：再也不處理任何提示
                    await asyncio.sleep(3600)
            if self.vgl_slam_log:
                cx, cy = x + self.cuvslam_offset[0], y + self.cuvslam_offset[1]
                msg = f"Successfully localized at {{{cx:.6f}, {cy:.6f}, 0.000000}}"
            else:
                msg = "Failed to localize in map. Error 3"
            self.cuvslam_busy = False
            await self.broadcast("/rosout", {"name": "visual_slam_node", "msg": msg})

    def blocked(self, x: float, y: float, pad: float = 0.0) -> bool:
        return any(x1 - pad <= x <= x2 + pad and y1 - pad <= y <= y2 + pad for x1, y1, x2, y2 in self.obstacles)

    def costmap_msg(self) -> dict:
        (ox, oy), r, (w, h) = self.costmap_origin, self.costmap_res, self.costmap_size
        data = []
        for j in range(h):
            y = oy + (j + 0.5) * r
            for i in range(w):
                x = ox + (i + 0.5) * r
                data.append(100 if self.blocked(x, y) else 99 if self.blocked(x, y, 0.3) else 0)
        return {"header": {"frame_id": "map"}, "info": {
            "resolution": r, "width": w, "height": h,
            "origin": {"position": {"x": ox, "y": oy, "z": 0.0}, "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}}},
                "data": data}

    def map_msg(self) -> dict:
        (ox, oy), r, (w, h) = self.map_origin, self.map_res, self.map_size
        data = []
        for j in range(h):
            y = oy + (j + 0.5) * r
            for i in range(w):
                x = ox + (i + 0.5) * r
                edge = i < 3 or j < 3 or i >= w - 3 or j >= h - 3
                data.append(-1 if (i < 2 or j < 2 or i >= w - 2 or j >= h - 2) else
                            100 if edge or self.blocked(x, y) else 0)
        return {"header": {"frame_id": "map"}, "info": {
            "resolution": r, "width": w, "height": h,
            "origin": {"position": {"x": ox, "y": oy, "z": 0.0}, "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}}},
                "data": data}

    async def publish_plan(self, gx: float, gy: float) -> None:
        n = max(2, int(math.dist((self.x, self.y), (gx, gy)) / 0.2) + 1)
        pts = [(self.x + (gx - self.x) * k / (n - 1), self.y + (gy - self.y) * k / (n - 1)) for k in range(n)]
        self.plans.append(pts)
        await self.broadcast("/plan", {"header": {"frame_id": "map", "stamp": _now_stamp()}, "poses": [
            {"header": {"frame_id": "map"}, "pose": {"position": {"x": x, "y": y, "z": 0.0},
                                                     "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}}}
            for x, y in pts]})

    def plannable(self, x: float, y: float) -> bool:
        return not self.blocked(x, y, 0.3) and not any(
            x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2 in self.unreachable)

    async def run_compute_path(self, ws, m: dict) -> None:
        p = m["args"]["goal"]["pose"]["position"]
        self.path_checks.append((round(p["x"], 3), round(p["y"], 3)))
        ok = self.plannable(p["x"], p["y"])
        await asyncio.sleep(0.05)
        await ws.send(json.dumps({"op": "action_result", "id": m["id"], "action": m["action"],
                                  "values": {"path": {"poses": [{}, {}, {}] if ok else []}},
                                  "status": 4 if ok else 6, "result": ok}))

    async def publish_status(self) -> None:
        await self.broadcast("/navigate_to_pose/_action/status", {"status_list": [
            {"goal_info": {"goal_id": {"uuid": list(k)}, "stamp": {"sec": self.stamps.get(k, 0), "nanosec": 0}},
             "status": s}
            # 跟真的 Nav2 一樣不保證順序：故意把最新的放最前面
            for k, s in reversed(list(self.goals.items()))]})

    async def periodic(self) -> None:
        while True:
            await self.broadcast("/visual_slam/status", {"vo_state": 1 if self.tracking else 0})
            if self.health_alive:
                h = self.health
                await self.broadcast("/planar_map_odom/status", {"data": (
                    f"source=wheel localized={h['localized']} publish_tf=True enforce=True "
                    f"pose_estimates={self.pose_estimates} "
                    f"counts={{'published': 1, 'tilt': 7, 'jump': 3}} map_odom=(1.0, 0.5, 0.52) "
                    f"tilt={h['tilt']} reason={h['reason']}"
                    + "".join(f" {k}={v}" for k, v in h.items() if k not in ("reason", "tilt", "localized")))})
            if self.tf_alive:
                ob = self.odom_to_base()
                await self.broadcast("/tf", {"transforms": [
                    _tf("map", "odom", *_compose(self.err, self.map_to_odom)),
                    _tf("odom", "base_link", *ob)]})
                await self.broadcast("/odom", {"header": {"frame_id": "odom", "stamp": _now_stamp()},
                                               "pose": {"pose": {"position": {"x": ob[0], "y": ob[1], "z": 0.0}}},
                                               "twist": {"twist": {"linear": {"x": self.v, "y": 0.0, "z": 0.0},
                                                                   "angular": {"x": 0.0, "y": 0.0, "z": self.w}}}})
            subs = set().union(*self.clients.values())
            self._tick = getattr(self, "_tick", 0) + 1
            if self.follower_alive:
                await self.follow_tick()
            if "/global_costmap/costmap" in subs and self.costmap_alive and self._tick % 5 == 1:
                await self.broadcast("/global_costmap/costmap", self.costmap_msg())
            if "/tf_static" in subs:
                from robot.geometry import _quat_mul
                q = (-0.5, 0.5, -0.5, 0.5)                # base_link → optical：標準旋轉、水平朝前
                s45 = math.sqrt(0.5)
                q_left, q_right = _quat_mul((0, 0, s45, s45), q), _quat_mul((0, 0, -s45, s45), q)   # 朝左、朝右
                await self.broadcast("/tf_static", {"transforms": [
                    {"header": {"frame_id": "base_link", "stamp": {"sec": 0, "nanosec": 0}}, "child_frame_id": f,
                     "transform": {"translation": dict(zip("xyz", m)), "rotation": dict(zip("xyzw", r))}}
                    for f, m, r in (("front_upper_window_color_optical_frame", self.color_mount, q),
                                    ("front_upper_window_depth_optical_frame", self.depth_mount, q),
                                    # ZED：彩色和深度同一個 frame（registered），放在 Orbbec 深度相機的位置
                                    (f"{ZED}_left_camera_frame_optical", self.depth_mount, q),
                                    # 左右 ZED：車身側面、朝外（左眼位置，跟 perceptor.yaml 的備用值一樣）
                                    (f"{ZED_LEFT}_left_camera_frame_optical", (-0.06, 0.199, 0.0457), q_left),
                                    (f"{ZED_RIGHT}_left_camera_frame_optical", (0.06, -0.199, 0.0457), q_right))
                    if self.side_static_tf or not f.startswith((ZED_LEFT, ZED_RIGHT))]})
            for t in (f"/{ZED}/zed_node/rgb/color/rect/camera_info",
                      f"/{ZED}/zed_node/depth/depth_registered/camera_info"):
                if t in subs:
                    await self.broadcast(t, self._camera_info(self.depth_k))
            if f"/{ZED}/zed_node/depth/depth_registered/compressedDepth" in subs:
                if self.depth_moving:
                    self.yaw += 5.0
                await self.broadcast(f"/{ZED}/zed_node/depth/depth_registered/compressedDepth",
                                     {"header": {"stamp": _now_stamp()}, **self.zed_depth_msg})
            if f"/{ZED}/zed_node/rgb/color/rect/image/compressed" in subs:
                import base64
                await self.broadcast(f"/{ZED}/zed_node/rgb/color/rect/image/compressed", {
                    "header": {"stamp": _now_stamp()}, "format": "jpeg",
                    "data": base64.b64encode(self.image_jpeg).decode()})
            for side, ns in (("left", ZED_LEFT), ("right", ZED_RIGHT)):
                for t in (f"/{ns}/zed_node/rgb/color/rect/camera_info",
                          f"/{ns}/zed_node/depth/depth_registered/camera_info"):
                    if t in subs:
                        await self.broadcast(t, self._camera_info(self.depth_k))
                t = f"/{ns}/zed_node/depth/depth_registered/compressedDepth"
                if t in subs:                                               # 深度跟前方同一張
                    await self.broadcast(t, {"header": {"stamp": _now_stamp()}, **self.zed_depth_msg})
                t = f"/{ns}/zed_node/rgb/color/rect/image/compressed"
                if t in subs and self.side_jpeg.get(side, b"") != b"":       # b"" = 這顆沒畫面（壞了、沒接）
                    import base64
                    await self.broadcast(t, {"header": {"stamp": _now_stamp()}, "format": "jpeg",
                                             "data": base64.b64encode(self.side_jpeg[side] or self.image_jpeg).decode()})
            if "/front_upper_window/color/camera_info" in subs:
                await self.broadcast("/front_upper_window/color/camera_info", self._camera_info(self.color_k))
            if "/front_upper_window/depth/camera_info" in subs:
                await self.broadcast("/front_upper_window/depth/camera_info", self._camera_info(self.depth_k))
            if "/front_upper_window/depth/image_raw" in subs:
                if self.depth_moving:
                    self.yaw += 5.0
                await self.broadcast("/front_upper_window/depth/image_raw", {
                    "header": {"stamp": _now_stamp()}, "width": self.cam_w, "height": self.cam_h,
                    "encoding": "16UC1", "is_bigendian": 0, "step": self.cam_w * 2, "data": self.depth_b64})
            if "/front_upper_window/color/image_raw/compressed" in subs:
                import base64
                await self.broadcast("/front_upper_window/color/image_raw/compressed", {
                    "header": {"stamp": _now_stamp()}, "format": "jpeg",
                    "data": base64.b64encode(self.image_jpeg).decode()})
            await asyncio.sleep(0.1)

    async def run_goal(self, key: tuple, msg: dict) -> None:
        p, q = msg["pose"]["position"], msg["pose"]["orientation"]
        self._clock += 1
        self.stamps[key] = self._clock
        self.goals[key] = 1
        await self.publish_status()
        await asyncio.sleep(0.1)
        self.goals[key] = 2
        await self.publish_status()
        if not self.plannable(p["x"], p["y"]):   # 跟真的 Nav2 一樣：規劃不出路時不放棄，一直重試、車子不動
            while self.goals[key] == 2:
                await self.broadcast("/rosout", {"name": "planner_server",
                                                 "msg": "GridBased: failed to create plan, no valid path found."})
                await asyncio.sleep(0.3)
            await self.publish_status()
            return
        if p["x"] > 15:                     # 模擬路被擋住
            await asyncio.sleep(0.3)
            self.goals[key] = 6
            await self.publish_status()
            return
        ticks = 0
        while self.goals[key] == 2:
            if ticks % 3 == 0:                  # planner_server 導航中一直重算
                await self.publish_plan(p["x"], p["y"])
            ticks += 1
            d = math.dist((self.x, self.y), (p["x"], p["y"]))
            if d < 0.05:
                self.yaw = math.degrees(2 * math.atan2(q["z"], q["w"]))
                self.goals[key] = 4
                break
            step = min(d, self.speed * 0.1)
            self.v = step / 0.1
            self.x += (p["x"] - self.x) / d * step
            self.y += (p["y"] - self.y) / d * step
            await asyncio.sleep(0.1)
            await self.publish_status()
        self.v = 0.0
        await self.publish_status()

    async def run_spin(self, ws, m: dict) -> None:
        """Nav2 /spin：原地轉 target_yaw；轉到的朝向會撞時中止（status 6），不轉。"""
        deg = math.degrees(m["args"]["target_yaw"])
        self.spins.append(round(deg, 6))
        status = 4
        if self.spin_blocked_if(self.yaw + deg):
            await asyncio.sleep(0.2)
            status = 6
        else:
            steps = max(1, int(abs(deg) / self.spin_rate_dps / 0.05))
            self.w = math.radians(deg) / (steps * 0.05)
            self._running_actions[m["id"]] = m["action"]
            for _ in range(steps):
                if m["id"] in self._cancelled_ids:      # Nav2 收到取消：停在現在的朝向
                    status = 5
                    break
                self.yaw += deg / steps
                await asyncio.sleep(0.05)
            self._running_actions.pop(m["id"], None)
            self.w = 0.0
        await self._send_result(ws, {"op": "action_result", "id": m["id"], "action": m["action"],
                                     "values": {"total_elapsed_time": {"sec": 1, "nanosec": 0}},
                                     "status": status, "result": status == 4})

    async def _send_result(self, ws, msg: dict) -> None:
        try:
            await ws.send(json.dumps(msg))
        except websockets.ConnectionClosed:
            pass

    def drop_connections(self) -> None:
        """模擬車子當機／WiFi 斷：直接切斷 TCP，不送 close frame（客戶端看到的是不正常斷線，1006）。"""
        for ws in list(self.clients):
            ws.transport.abort()

    async def run_shift(self, ws, m: dict) -> None:
        """Nav2 /drive_on_heading（前進）、/backup（後退）：沿車頭方向直線移動。"""
        d = abs(m["args"]["target"]["x"]) * (1 if m["action"] == "/drive_on_heading" else -1)
        self.shifts.append(round(d, 6))
        status = 4
        if self.shift_blocked_if(d):
            await asyncio.sleep(0.2)
            status = 6
        else:
            steps = max(5, int(abs(d) / self.shift_speed_mps / 0.05))
            h = math.radians(self.yaw)
            self.v = d / (steps * 0.05)
            self._running_actions[m["id"]] = m["action"]
            for _ in range(steps):
                if m["id"] in self._cancelled_ids:
                    status = 5
                    break
                self.x += math.cos(h) * d / steps
                self.y += math.sin(h) * d / steps
                await asyncio.sleep(0.05)
            self._running_actions.pop(m["id"], None)
            self.v = 0.0
        await self._send_result(ws, {"op": "action_result", "id": m["id"], "action": m["action"],
                                     "values": {}, "status": status, "result": status == 4})

    async def handler(self, ws) -> None:
        self.clients[ws] = set()
        try:
            async for raw in ws:
                m = json.loads(raw)
                op = m["op"]
                if op == "subscribe":
                    self.clients[ws].add(m["topic"])
                    if m["topic"] == "/map":    # latched：新的訂閱馬上收到
                        await ws.send(json.dumps({"op": "publish", "topic": "/map", "msg": self.map_msg()}))
                    self.max_depth_subs = max(self.max_depth_subs, sum(
                        "depth_registered" in t and not t.endswith("camera_info") for t in self.clients[ws]))
                elif op == "publish":
                    self.received.append((m["topic"], m["msg"]))
                    if m["topic"] == "/goal_pose":
                        key = tuple(uuidlib.uuid4().bytes)
                        asyncio.create_task(self.run_goal(key, m["msg"]))
                    elif m["topic"] == "/follow_person/cmd":
                        self.on_follow_cmd(json.loads(m["msg"]["data"]))
                    elif m["topic"] == "/visual_localization/trigger_localization":
                        self.trigger_vgl()
                    elif m["topic"] == "/initialpose":
                        self.pose_estimates += 1
                        if self.cuvslam_busy:
                            self._cv_interrupted = True      # guard 會呼叫 set_slam_pose
                        pp = m["msg"]["pose"]["pose"]
                        q = pp["orientation"]
                        self.set_reported(pp["position"]["x"], pp["position"]["y"], 2 * math.atan2(q["z"], q["w"]))
                        self.health = {"reason": "ok", "tilt": 0.4, "localized": "True"}
                elif op == "unsubscribe":
                    self.clients[ws].discard(m["topic"])
                elif op == "send_action_goal" and m["action"] == "/spin":
                    asyncio.create_task(self.run_spin(ws, m))
                elif op == "send_action_goal" and m["action"] == "/compute_path_to_pose":
                    asyncio.create_task(self.run_compute_path(ws, m))
                elif op == "send_action_goal" and m["action"] in ("/drive_on_heading", "/backup"):
                    asyncio.create_task(self.run_shift(ws, m))
                elif op == "cancel_action_goal":
                    self.action_cancels.append(("op", m["id"]))
                    self._cancelled_ids.add(m["id"])
                elif op == "call_service":
                    if m["service"] == "/rosapi/nodes":
                        values = {"nodes": self.nodes}
                    elif m["service"] in ("/spin/_action/cancel_goal", "/drive_on_heading/_action/cancel_goal",
                                          "/backup/_action/cancel_goal"):
                        action = m["service"].split("/_action")[0]
                        self.action_cancels.append(("service", action))
                        self._cancelled_ids |= {i for i, a in self._running_actions.items() if a == action}
                        values = {"return_code": 0}
                    elif m["service"] == "/navigate_to_pose/_action/cancel_goal":
                        for k, s in self.goals.items():
                            if s in (1, 2):
                                self.goals[k] = 5
                        await self.publish_status()
                        values = {"return_code": 0}
                    else:
                        await ws.send(json.dumps({"op": "service_response", "id": m["id"],
                                                  "service": m["service"], "result": False,
                                                  "values": "service not found"}))
                        continue
                    await ws.send(json.dumps({"op": "service_response", "id": m["id"],
                                              "service": m["service"], "result": True, "values": values}))
        except websockets.ConnectionClosed:
            pass                                # drop_connections()／客戶端斷線
        finally:
            self.clients.pop(ws, None)


def _now_stamp(offset_s: float = 0.0) -> dict:
    t = time.time() + offset_s
    return {"sec": int(t), "nanosec": int((t % 1) * 1e9)}


def _compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]


def _inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return -c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]


def _tf(parent: str, child: str, x: float, y: float, yaw: float) -> dict:
    return {"header": {"frame_id": parent, "stamp": {"sec": 0, "nanosec": 0}}, "child_frame_id": child,
            "transform": {"translation": {"x": x, "y": y, "z": 0.0},
                          "rotation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}}}


async def serve(port: int = 9090, **kw):
    fake = FakePerceptor(**kw)
    server = await websockets.serve(fake.handler, "127.0.0.1", port)
    task = asyncio.create_task(fake.periodic())
    return fake, server, task


async def main():
    _, server, _ = await serve(int(os.environ.get("PORT", 9090)), drive_speed=1.0)
    print("fake rosbridge on ws://127.0.0.1:9090 (Ctrl-C to stop)")
    await server.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())

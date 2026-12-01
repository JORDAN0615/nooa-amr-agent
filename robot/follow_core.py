"""跟隨人的核心邏輯：純 Python，不依賴 ROS，也不 import robot 裡的其他東西。

車上的 person_follower 節點（car/nooa_follow/person_follower_node.py）和假機器人（fake_rosbridge.py）
用的是同一份程式，所以 Mac 上的測試驗的就是車上會跑的邏輯。

輸入（每 0.1 s 一次）：
  - 現在的時間（秒，單調遞增）
  - 車子在 map 的位置 (x, y, yaw 弧度)
  - 看到的人：{編號: Person(map x, y, 看到的時間)}。編號來自 yolo_ros 的追蹤器（BoT-SORT）。
  - 定位是否健康
輸出：Tick(state, goal, done, reason)
  - goal 不是 None → 發到 Nav2 跟隨行為樹的 /goal_update
  - done → 結束：車上節點取消 Nav2 任務，車子停下

安全規則（都寫死在這裡，不交給模型）：
  - 離人不到 min_dist_m（或已經在 standoff_m 內）→ 不前進，原地轉向面對他
  - 目標短暫不見（轉彎、被擋）：開到他最後出現的地方、沿他走的方向再多 search_ahead_m，車頭朝那邊；
    在預測位置 reacquire_m 內冒出一個「跟隨期間沒跟他同時出現過」的新編號，就當成同一個人（追蹤器換編號）
  - 超過 search_timeout_s 還找不到 → 結束（lost），回報最後看到的位置
  - Mac 超過 keepalive_timeout_s 沒送 keepalive（agent 當掉、斷線）→ 結束
  - 超過 max_duration_s、定位不健康、目標點超出 bounds → 結束
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

DEFAULTS = {
    "standoff_m": 1.0,            # 停在人後方多遠（沿著「車子→人」的連線）。2026-12-01 Jordan 改成 1 m：
                                  # 人的距離改用腳那塊的 ZED 深度（legs_point），近到只看得到腳也算得出來；
                                  # 編號換了由 _reacquire 接回
    "min_dist_m": 0.8,            # 比這個近就不前進
    "searching_after_s": 0.6,     # 超過這麼久沒有新偵測才算 searching（只是狀態顯示，不影響目標）
    "lost_timeout_s": 3.0,        # 開始跟的時候：目標多久沒看到就不算「在畫面裡」
    "search_timeout_s": 10.0,     # 跟隨中目標不見，最多找多久（開到最後位置、接新編號）才算跟丟
    "search_ahead_m": 1.0,        # 找人時開到「最後位置 + 他走的方向 × 這麼遠」（轉角後面）
    "reacquire_m": 1.5,           # 預測位置多近的新編號算同一個人
    "max_speed_mps": 1.8,         # 算人走路速度時的上限（深度跳動時不要外插太遠）
    "max_duration_s": 300.0,      # 一次最多跟多久（agent 可以要求更短，不能更長）
    "keepalive_timeout_s": 3.0,   # Mac 多久沒送 keepalive 就停
    "max_start_dist_m": 8.0,      # 開始時目標太遠就不跟（深度不準、多半認錯人）
    "goal_update_min_m": 0.15,    # 目標點移動超過這個才發新的（少讓 Nav2 重新規劃）
    "goal_update_min_deg": 15.0,
    "speed_limit_mps": 0.7,       # 跟隨時的車速上限（車上節點發 Nav2 /speed_limit；Nav2 的 vx_max 跟隨時也調到 0.7，
                                  # 一般導航 0.35。2026-12-01：人走 1 m/s，0.35 追不上）
    "bounds": None,               # {"x_min", "x_max", "y_min", "y_max"}：目標點不能超出
}

# 結束狀態（done = True）
TERMINAL = ("stopped", "lost", "timeout", "localization", "out_of_bounds", "keepalive", "nav_failed", "not_found")
STATES = ("idle", "following", "holding", "searching") + TERMINAL


@dataclass
class Person:
    id: int
    x: float          # map
    y: float
    t: float          # 看到的時間（影像時間戳，跟 now 同一個時鐘）


@dataclass
class Goal:
    x: float
    y: float
    yaw: float        # 弧度

    def far_from(self, other: "Goal | None", min_m: float, min_deg: float) -> bool:
        if other is None:
            return True
        d_yaw = abs((math.degrees(self.yaw - other.yaw) + 180) % 360 - 180)
        return math.dist((self.x, self.y), (other.x, other.y)) >= min_m or d_yaw >= min_deg


@dataclass
class Tick:
    state: str
    goal: Goal | None = None      # 不是 None：發到 /goal_update
    done: bool = False
    reason: str = ""


def base_to_map(px: float, py: float, robot: tuple[float, float, float]) -> tuple[float, float]:
    """base_link 座標 (前 +x、左 +y) → map 座標。robot 要是「拍照當下」的位置。"""
    rx, ry, ryaw = robot
    c, s = math.cos(ryaw), math.sin(ryaw)
    return rx + c * px - s * py, ry + s * px + c * py


def follow_goal(robot: tuple[float, float, float], person: tuple[float, float], standoff: float,
                min_dist: float) -> tuple[Goal, bool]:
    """回傳 (目標, 是否在前進)。目標在「車子→人」連線上、離人 standoff，車頭朝向人。
    已經比 standoff（或 min_dist）近：目標就是車子現在的位置，只轉向面對人（不前進）。"""
    dx, dy = person[0] - robot[0], person[1] - robot[1]
    d = math.hypot(dx, dy)
    yaw = math.atan2(dy, dx) if d > 1e-6 else robot[2]
    if d <= max(standoff, min_dist):
        return Goal(robot[0], robot[1], yaw), False
    k = (d - standoff) / d
    return Goal(robot[0] + dx * k, robot[1] + dy * k, yaw), True


def legs_point(depth, box, k) -> tuple[float, float, float] | None:
    """人的位置（相機 optical 座標，公尺）：只用 2D 框裡「腳」那塊的深度（2026-12-01）。

    depth：H×W 公尺（numpy float，NaN／0 = 沒有值），跟彩色對齊（ZED depth_registered）。
    box：(x1, y1, x2, y2) 彩色像素。k：(fx, fy, cx, cy)。
    鏡頭在膝蓋高度，人近的時候只看得到腳；整個框的深度大半是後面的走道、反光地板、旁邊的紙箱。
    取框的 55%～90% 高、中間 60% 寬；兩腳中間看到的背景用「最近的 20% + 0.4 m」濾掉。像素不夠就回 None。
    """
    import numpy as np
    h, w = depth.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    r0, r1 = int(max(0, y1 + 0.55 * bh)), int(min(h, y1 + 0.90 * bh))
    c0, c1 = int(max(0, x1 + 0.20 * bw)), int(min(w, x1 + 0.80 * bw))
    if r1 <= r0 or c1 <= c0:
        return None
    sub = np.asarray(depth[r0:r1, c0:c1], dtype=np.float32)
    v = sub[np.isfinite(sub) & (sub > 0.1)]
    if v.size < 30:
        return None
    v = v[v <= np.percentile(v, 20) + 0.4]
    if v.size < 30:
        return None
    z = float(np.median(v))
    fx, fy, cx, cy = k
    u, vp = (x1 + x2) / 2.0, (r0 + r1) / 2.0
    return (u - cx) / fx * z, (vp - cy) / fy * z, z


def _in_bounds(x: float, y: float, b: dict | None) -> bool:
    return not b or (b["x_min"] <= x <= b["x_max"] and b["y_min"] <= y <= b["y_max"])


@dataclass
class FollowController:
    cfg: dict = field(default_factory=dict)
    state: str = "idle"
    req: str | None = None
    target: int | None = None
    reason: str = ""
    started: float = 0.0
    max_s: float = 0.0
    standoff: float = 1.0
    last_keepalive: float = 0.0
    last_seen: float = 0.0
    last_person: Person | None = None
    last_goal: Goal | None = None
    last_dist: float | None = None
    goals_sent: int = 0
    vel: tuple[float, float] = (0.0, 0.0)            # 人在 map 的速度（m/s，平滑過）
    others: set = field(default_factory=set)         # 跟隨期間跟目標同時出現過的編號（不能接成目標）
    switches: list = field(default_factory=list)     # 換過的編號 [(舊, 新)]
    _vel_ref: Person | None = None                   # 算速度用的上一個樣本

    def __post_init__(self):
        self.cfg = {**DEFAULTS, **(self.cfg or {})}

    @property
    def done(self) -> bool:
        return self.state in TERMINAL

    @property
    def active(self) -> bool:
        return self.state in ("following", "holding", "searching")

    def _end(self, state: str, reason: str) -> Tick:
        self.state, self.reason = state, reason
        return Tick(state, None, True, reason)

    # ── 指令 ─────────────────────────────────────────────────────
    def start(self, now: float, req: str, target: int, people: dict[int, Person],
              robot: tuple[float, float, float], max_s: float | None = None,
              standoff: float | None = None) -> Tick:
        c = self.cfg
        self.req, self.target, self.started, self.last_keepalive = req, int(target), now, now
        self.max_s = min(float(max_s or c["max_duration_s"]), c["max_duration_s"])
        self.standoff = max(float(standoff or c["standoff_m"]), c["min_dist_m"])
        self.last_goal, self.last_dist, self.goals_sent = None, None, 0
        self.vel, self.others, self.switches, self._vel_ref = (0.0, 0.0), set(), [], None
        p = people.get(self.target)
        if p is None or now - p.t > c["lost_timeout_s"]:
            seen = sorted(i for i, q in people.items() if now - q.t <= c["lost_timeout_s"])
            self.last_person = None
            return self._end("not_found", f"person {self.target} is not in view now (in view: {seen or 'nobody'})")
        d = math.dist((robot[0], robot[1]), (p.x, p.y))
        if d > c["max_start_dist_m"]:
            self.last_person = p
            return self._end("not_found", f"person {self.target} is {d:.1f} m away, farther than "
                                          f"{c['max_start_dist_m']:.0f} m; too far to follow reliably")
        self.state, self.reason, self.last_seen, self.last_person, self._vel_ref = "following", "", p.t, p, p
        return Tick("following")

    def keepalive(self, now: float, req: str) -> None:
        if req == self.req:
            self.last_keepalive = now

    def stop(self, reason: str = "stopped by the operator") -> Tick:
        if self.active:
            return self._end("stopped", reason)
        return Tick(self.state, None, self.done, self.reason)

    def nav_failed(self, reason: str) -> Tick:
        if self.active:
            return self._end("nav_failed", f"Nav2 stopped following: {reason}")
        return Tick(self.state, None, self.done, self.reason)

    # ── 每 0.1 s ────────────────────────────────────────────────
    def step(self, now: float, robot: tuple[float, float, float], people: dict[int, Person],
             localization_ok: bool = True, localization_why: str = "") -> Tick:
        if not self.active:
            return Tick(self.state, None, self.done, self.reason)
        c = self.cfg
        if now - self.last_keepalive > c["keepalive_timeout_s"]:
            return self._end("keepalive", f"no keepalive from the operator side for "
                                          f"{now - self.last_keepalive:.1f} s (agent stopped or disconnected)")
        if now - self.started > self.max_s:
            return self._end("timeout", f"followed for {self.max_s:.0f} s (the time limit)")
        if not localization_ok:
            return self._end("localization", f"localization is not healthy ({localization_why or 'unknown'})")
        p = people.get(self.target)
        fresh = p is not None and p.t > self.last_seen - 1e-9 and now - p.t <= c["lost_timeout_s"]
        if not fresh:
            q = self._reacquire(now, people)
            if q is not None:
                self.switches.append((self.target, q.id))
                self.target, p, fresh = q.id, q, True
        if fresh:
            self._track(p)
            self.others |= {i for i, q in people.items() if i != self.target and abs(q.t - p.t) <= 0.5}
        unseen = now - self.last_seen
        if unseen > c["search_timeout_s"]:
            lp = self.last_person
            return self._end("lost", f"lost person {self.target}: not seen for {unseen:.1f} s "
                                     f"(last seen at map ({lp.x:.2f}, {lp.y:.2f}); drove to where they were last "
                                     "seen and looked, but they did not come back into view)")
        lp = self.last_person
        self.last_dist = math.dist((robot[0], robot[1]), (lp.x, lp.y))
        if not fresh:                          # 這一輪沒有新偵測
            if unseen <= c["searching_after_s"]:
                return Tick(self.state)        # 偵測只有約 3～10 Hz，兩次之間照舊
            self.state = "searching"           # 轉彎、被擋：開到他最後出現的地方（再往他走的方向多一點）
            goal, _ = follow_goal(robot, self._search_point(), c["min_dist_m"], c["min_dist_m"])
            return self._send(goal, c)
        goal, moving = follow_goal(robot, (lp.x, lp.y), self.standoff, c["min_dist_m"])
        if moving and not _in_bounds(goal.x, goal.y, c["bounds"]):
            return self._end("out_of_bounds", f"person {self.target} went outside the allowed area "
                                              f"(goal ({goal.x:.2f}, {goal.y:.2f}) is out of {c['bounds']})")
        self.state = "following" if moving else "holding"
        return self._send(goal, c)

    def _send(self, goal: Goal, c: dict) -> Tick:
        if not _in_bounds(goal.x, goal.y, c["bounds"]) or \
                not goal.far_from(self.last_goal, c["goal_update_min_m"], c["goal_update_min_deg"]):
            return Tick(self.state)
        self.last_goal = goal
        self.goals_sent += 1
        return Tick(self.state, goal)

    def _track(self, p: Person) -> None:
        """記下目標最新的位置；每隔約 0.2 s 取一次樣本算他走的速度（平滑、限速）。"""
        ref, c = self._vel_ref, self.cfg
        if ref is not None and p.t - ref.t >= 0.19:
            vx, vy = (p.x - ref.x) / (p.t - ref.t), (p.y - ref.y) / (p.t - ref.t)
            sp = math.hypot(vx, vy)
            if sp > c["max_speed_mps"]:
                vx, vy = vx * c["max_speed_mps"] / sp, vy * c["max_speed_mps"] / sp
            self.vel = (0.5 * self.vel[0] + 0.5 * vx, 0.5 * self.vel[1] + 0.5 * vy)
        if ref is None or p.t - ref.t >= 0.19:
            self._vel_ref = p
        self.last_person, self.last_seen = p, p.t

    def _search_point(self) -> tuple[float, float]:
        """他最後出現的地方，沿著他走的方向再多 search_ahead_m（站著不動就是原地）。"""
        lp, (vx, vy) = self.last_person, self.vel
        sp = math.hypot(vx, vy)
        if sp < 0.2:
            return lp.x, lp.y
        k = self.cfg["search_ahead_m"] / sp
        return lp.x + vx * k, lp.y + vy * k

    def _reacquire(self, now: float, people: dict[int, Person]) -> Person | None:
        """目標不見時，預測位置附近剛出現的新編號（跟隨期間沒跟他同時出現過）→ 當成同一個人。"""
        lp, c = self.last_person, self.cfg
        if lp is None:
            return None
        dt = min(now - self.last_seen, 3.0)
        px, py = lp.x + self.vel[0] * dt, lp.y + self.vel[1] * dt
        best = None
        for i, q in people.items():
            if i == self.target or i in self.others or now - q.t > 0.5 or q.t <= self.last_seen:
                continue
            d = min(math.dist((q.x, q.y), (px, py)), math.dist((q.x, q.y), (lp.x, lp.y)))
            if d <= c["reacquire_m"] and (best is None or d < best[0]):
                best = (d, q)
        return None if best is None else best[1]

    # ── 給 Mac 看的 JSON ─────────────────────────────────────────
    def status(self, now: float) -> dict:
        lp = self.last_person
        return {"req": self.req, "state": self.state, "target_id": self.target, "reason": self.reason,
                "elapsed_s": round(now - self.started, 1) if self.req else 0.0,
                "dist_m": None if self.last_dist is None else round(self.last_dist, 2),
                "last_seen_s_ago": round(now - self.last_seen, 1) if lp else None,
                "person": None if lp is None else {"x": round(lp.x, 2), "y": round(lp.y, 2)},
                "goal": None if self.last_goal is None else
                {"x": round(self.last_goal.x, 2), "y": round(self.last_goal.y, 2),
                 "yaw_deg": round(math.degrees(self.last_goal.yaw), 1)},
                "goals_sent": self.goals_sent, "switched_ids": self.switches}


def people_report(now: float, robot: tuple[float, float, float], people: dict[int, Person],
                  max_age_s: float) -> dict:
    """/follow_person/people 的內容：最近看到的人，map 位置、距離、在車子的哪個方向（+ 左、- 右）。"""
    out = []
    for i, p in sorted(people.items()):
        if now - p.t > max_age_s:
            continue
        dx, dy = p.x - robot[0], p.y - robot[1]
        bearing = (math.degrees(math.atan2(dy, dx) - robot[2]) + 180) % 360 - 180
        out.append({"id": i, "x": round(p.x, 2), "y": round(p.y, 2), "dist_m": round(math.hypot(dx, dy), 2),
                    "bearing_deg": round(bearing, 0), "seen_s_ago": round(now - p.t, 1)})
    return {"frame": "map", "robot": {"x": round(robot[0], 2), "y": round(robot[1], 2),
                                      "yaw_deg": round(math.degrees(robot[2]), 1)}, "people": out}

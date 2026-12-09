"""為車上 yolo_ros（yolo_node.py 與 tracking_node.py）加上「按需訂閱（Lazy Subscribe）」（2026-12-09）。

原因：
  ZED 彩色 1920x1200 bgra8 每秒 15 張（138 MB/s）。即使沒有人在用 list_people / find_person / follow_person，
  yolo_node 與 tracking_node 只要常駐訂閱 image_raw，rclpy 每秒仍會反序列化 276 MB 影像進 Python，
  白吃 60~110% CPU 並佔用 GPU context，干擾移動時的 cuVSLAM。

改法（環境變數 YOLO_LAZY_SUB=1 時啟用，預設開；設 0 則維持原行為）：
  - TensorRT engine 在 on_activate 時仍正常載入並熱待機（之後喚醒 < 0.3 s，不用重載 30 s）。
  - 訂閱 /follow_person/yolo_active（std_msgs/Bool，由 person_follower_node 依任務需求發送）：
      * False（啟動預設／閒置超時）：destroy_subscription 退訂 image_raw → 0% CPU、0% GPU。
      * True（收到 wake / follow）：重新 create_subscription 訂閱 image_raw → 立刻開始偵測與追蹤。

用法（車上 MIC 主機）：
  python3 ~/nooa_follow/patch_yolo_lazy.py ~/nooa_follow/ws/src/yolo_ros/yolo_ros/yolo_ros
"""
import shutil
import sys
from pathlib import Path

YOLO_MARK = "NOOA patch (2026-12-09): YOLO_LAZY_SUB"
TRACK_MARK = "NOOA patch (2026-12-09): TRACK_LAZY_SUB"


def patch_yolo(path: Path) -> None:
    src = path.read_text()
    if YOLO_MARK in src:
        print(f"already patched: {path}")
        return

    anchor_act = '''        self._sub = self.create_subscription(
            Image, "image_raw", self.image_cb, self.image_qos_profile
        )'''
    repl_act = '''        # NOOA patch (2026-12-09): YOLO_LAZY_SUB — unsubscribe image_raw when idle (0% CPU/GPU)
        import os as _os
        from std_msgs.msg import Bool as _Bool
        self._sub = None
        self._lazy_sub = _os.environ.get("YOLO_LAZY_SUB", "0") == "1"
        self._active_sub = self.create_subscription(
            _Bool, "/follow_person/yolo_active", self._on_yolo_active, 10
        )
        if self._lazy_sub:
            self.enable = False
            self.get_logger().info(f"[{self.get_name()}] YOLO_LAZY_SUB=1: warm standby (waiting for /follow_person/yolo_active)")
        else:
            self._sub = self.create_subscription(
                Image, "image_raw", self.image_cb, self.image_qos_profile
            )'''

    anchor_deact = '''        self.destroy_subscription(self._sub)
        self._sub = None'''
    repl_deact = '''        if getattr(self, "_sub", None) is not None:
            self.destroy_subscription(self._sub)
            self._sub = None
        if getattr(self, "_active_sub", None) is not None:
            self.destroy_subscription(self._active_sub)
            self._active_sub = None'''

    anchor_en = '''        self.enable = request.data
        response.success = True
        return response'''
    repl_en = '''        self._set_image_sub(bool(request.data))
        response.success = True
        return response

    def _set_image_sub(self, active: bool) -> None:
        self.enable = active
        if active:
            if self._sub is None:
                self._sub = self.create_subscription(
                    Image, "image_raw", self.image_cb, self.image_qos_profile
                )
                self.get_logger().info(f"[{self.get_name()}] lazy-sub: ACTIVE (subscribed image_raw)")
        else:
            if self._sub is not None:
                self.destroy_subscription(self._sub)
                self._sub = None
                self.get_logger().info(f"[{self.get_name()}] lazy-sub: IDLE (unsubscribed image_raw)")

    def _on_yolo_active(self, msg) -> None:
        if getattr(self, "_lazy_sub", False):
            self._set_image_sub(bool(msg.data))'''

    for name, a in (("activate", anchor_act), ("deactivate", anchor_deact), ("enable", anchor_en)):
        if src.count(a) != 1:
            raise RuntimeError(f"yolo_node.py anchor '{name}' count={src.count(a)} != 1")

    bak = path.with_name(path.name + ".orig-lazy")
    if not bak.exists():
        shutil.copy2(path, bak)
    src = src.replace(anchor_act, repl_act, 1).replace(anchor_deact, repl_deact, 1).replace(anchor_en, repl_en, 1)
    path.write_text(src)
    print(f"patched {path} (backup {bak.name})")


def patch_tracking(path: Path) -> None:
    src = path.read_text()
    if TRACK_MARK in src:
        print(f"already patched: {path}")
        return

    anchor_act = '''        # Subs
        self.image_sub = message_filters.Subscriber(
            self, Image, "image_raw", qos_profile=image_qos_profile
        )
        self.detections_sub = message_filters.Subscriber(
            self, DetectionArray, "detections", qos_profile=10
        )

        self._synchronizer = message_filters.ApproximateTimeSynchronizer(
            (self.image_sub, self.detections_sub), 10, 0.5
        )
        self._synchronizer.registerCallback(self.detections_cb)'''
    repl_act = '''        # NOOA patch (2026-12-09): TRACK_LAZY_SUB — unsubscribe image_raw when idle
        import os as _os
        from std_msgs.msg import Bool as _Bool
        self._image_qos_profile = image_qos_profile
        self.image_sub = None
        self.detections_sub = None
        self._synchronizer = None
        self._lazy_sub = _os.environ.get("YOLO_LAZY_SUB", "0") == "1"
        self._active_sub = self.create_subscription(
            _Bool, "/follow_person/yolo_active", self._on_yolo_active, 10
        )
        if self._lazy_sub:
            self.get_logger().info(f"[{self.get_name()}] YOLO_LAZY_SUB=1: warm standby (waiting for /follow_person/yolo_active)")
        else:
            self._set_sync_subs(True)'''

    anchor_deact = '''        self.destroy_subscription(self.image_sub.sub)
        self.destroy_subscription(self.detections_sub.sub)

        del self._synchronizer
        self._synchronizer = None'''
    repl_deact = '''        self._set_sync_subs(False)
        if getattr(self, "_active_sub", None) is not None:
            self.destroy_subscription(self._active_sub)
            self._active_sub = None'''

    anchor_end = '''        return TransitionCallbackReturn.SUCCESS

    def on_cleanup'''
    repl_end = '''        return TransitionCallbackReturn.SUCCESS

    def _set_sync_subs(self, active: bool) -> None:
        if active:
            if self._synchronizer is None:
                self.image_sub = message_filters.Subscriber(
                    self, Image, "image_raw", qos_profile=self._image_qos_profile
                )
                self.detections_sub = message_filters.Subscriber(
                    self, DetectionArray, "detections", qos_profile=10
                )
                self._synchronizer = message_filters.ApproximateTimeSynchronizer(
                    (self.image_sub, self.detections_sub), 10, 0.5
                )
                self._synchronizer.registerCallback(self.detections_cb)
                self.get_logger().info(f"[{self.get_name()}] lazy-sub: ACTIVE (subscribed image_raw + detections)")
        else:
            had = self._synchronizer is not None or self.image_sub is not None or self.detections_sub is not None
            if self.image_sub is not None:
                self.destroy_subscription(self.image_sub.sub)
                self.image_sub = None
            if self.detections_sub is not None:
                self.destroy_subscription(self.detections_sub.sub)
                self.detections_sub = None
            self._synchronizer = None
            if had and getattr(self, "_lazy_sub", False):
                self.get_logger().info(f"[{self.get_name()}] lazy-sub: IDLE (unsubscribed image_raw + detections)")

    def _on_yolo_active(self, msg) -> None:
        if getattr(self, "_lazy_sub", False):
            self._set_sync_subs(bool(msg.data))

    def on_cleanup'''

    for name, a in (("activate", anchor_act), ("deactivate", anchor_deact), ("end", anchor_end)):
        if src.count(a) != 1:
            raise RuntimeError(f"tracking_node.py anchor '{name}' count={src.count(a)} != 1")

    bak = path.with_name(path.name + ".orig-lazy")
    if not bak.exists():
        shutil.copy2(path, bak)
    src = src.replace(anchor_act, repl_act, 1).replace(anchor_deact, repl_deact, 1).replace(anchor_end, repl_end, 1)
    path.write_text(src)
    print(f"patched {path} (backup {bak.name})")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    root = Path(sys.argv[1])
    patch_yolo(root / "yolo_node.py")
    patch_tracking(root / "tracking_node.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())

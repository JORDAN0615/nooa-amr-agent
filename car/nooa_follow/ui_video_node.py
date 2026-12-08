"""車上的縮圖節點：把 ZED 的大張 JPEG 縮小再發，給網頁 UI 經 rosbridge 看（2026-12-02；12-08 加左右相機）。

為什麼：網頁直接拿 1920x1200 的 ZED 影像（每張約 0.7 MB）經 rosbridge 轉，rosbridge 是 Python、車上負載高時
處理不過來，送不出去的訊息堆在記憶體裡（跑了 22 小時漲到 20 GB），相機畫面剩 0.1 fps，agent 的連線也被拖斷。
這裡在車上先縮成 960 寬、JPEG 品質 70（每張約 50～60 KB），rosbridge 要搬的資料少十幾倍。

  前 /zed_48131268/zed_node/rgb/color/rect/image/compressed  →  /nooa_ui/front/compressed
  左 /zed_46097869/zed_node/rgb/color/rect/image/compressed  →  /nooa_ui/left/compressed
  右 /zed_46029629/zed_node/rgb/color/rect/image/compressed  →  /nooa_ui/right/compressed
三顆設定一樣（Jordan 2026-12-08：「先跟前相機一樣」），各自最多 max_fps 張／秒。header 原樣保留（時間戳、frame）。

省資源：某顆的輸出沒人訂閱（網頁沒在看）超過 idle_s 秒，就連 ZED 的壓縮影像也取消訂閱。ZED 驅動只在有人訂閱時
才把影像壓成 JPEG（1920x1200、每秒 15 張，很吃 CPU），所以沒人看的相機完全不花力氣。有人訂閱後 1 秒內開始收。

在 MIC 上啟動（uid 1000，跟 yolo_ros 一樣，FastDDS 共享記憶體才收得到）：
  docker exec -d -u 1000:1001 -e HOME=/tmp nooa-follow bash -c "source /opt/ros/humble/setup.bash && \\
    cd /work && python3 ui_video_node.py > /tmp/ui_video.log 2>&1"
參數（--ros-args -p）：cameras（"名字=輸入 topic" 的字串陣列，輸出 /nooa_ui/<名字>/compressed）、width、quality、
max_fps、idle_s
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage

CAMERAS = [
    "front=/zed_48131268/zed_node/rgb/color/rect/image/compressed",
    "left=/zed_46097869/zed_node/rgb/color/rect/image/compressed",     # 46097869 左（zedx_mount_tf left_lower_window）
    "right=/zed_46029629/zed_node/rgb/color/rect/image/compressed",    # 46029629 右（Jordan 2026-12-07：29 是右）
]


class Cam:
    def __init__(self, name: str, topic: str, pub):
        self.name, self.topic, self.pub = name, topic, pub
        self.sub = None
        self.last = self.watched_at = 0.0
        self.n, self.ms, self.t_report, self.kb = 0, 0.0, time.monotonic(), 0


class UiVideo(Node):
    def __init__(self):
        super().__init__("nooa_ui_video")
        p = self.declare_parameter
        self.width = int(p("width", 960).value)
        self.quality = int(p("quality", 70).value)
        self.period = 1.0 / float(p("max_fps", 10.0).value)
        self.idle_s = float(p("idle_s", 10.0).value)
        self.cams: list[Cam] = []
        for spec in p("cameras", CAMERAS).value:
            name, topic = spec.split("=", 1)
            pub = self.create_publisher(CompressedImage, f"/nooa_ui/{name}/compressed", qos_profile_sensor_data)
            self.cams.append(Cam(name, topic, pub))
        cv2.setNumThreads(1)                                  # 車上 CPU 已經很忙，別開 12 條執行緒
        self.create_timer(1.0, self.check_watchers)
        self.get_logger().info("cameras: " + ", ".join(f"{c.name} <- {c.topic}" for c in self.cams))

    def check_watchers(self) -> None:
        """有人訂閱輸出才訂閱 ZED 的壓縮影像；沒人看超過 idle_s 秒就取消（ZED 就不再壓這顆）。"""
        now = time.monotonic()
        for c in self.cams:
            if c.pub.get_subscription_count() > 0:
                c.watched_at = now
                if c.sub is None:
                    c.sub = self.create_subscription(CompressedImage, c.topic, lambda m, c=c: self.on_image(c, m),
                                                     qos_profile_sensor_data)
                    c.n, c.ms, c.t_report = 0, 0.0, now
                    self.get_logger().info(f"{c.name}: someone is watching, subscribing {c.topic}")
            elif c.sub is not None and now - c.watched_at > self.idle_s:
                self.destroy_subscription(c.sub)
                c.sub = None
                self.get_logger().info(f"{c.name}: nobody watching for {self.idle_s:.0f} s, unsubscribed")

    def on_image(self, c: Cam, msg: CompressedImage) -> None:
        now = time.monotonic()
        if now - c.last < self.period or c.pub.get_subscription_count() == 0:
            return
        c.last = now
        t0 = time.perf_counter()
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_REDUCED_COLOR_2   # 解碼時直接縮一半，快很多
                           if self.width <= 960 else cv2.IMREAD_COLOR)
        if img is None:
            return
        h, w = img.shape[:2]
        if w != self.width:
            img = cv2.resize(img, (self.width, round(h * self.width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        out = CompressedImage()
        out.header, out.format = msg.header, "jpeg"
        out.data = buf.tobytes()
        c.pub.publish(out)
        c.ms += (time.perf_counter() - t0) * 1000
        c.n += 1
        c.kb = len(out.data) // 1024
        if now - c.t_report > 30:
            self.get_logger().info(f"{c.name}: {c.n / (now - c.t_report):.1f} fps, {c.ms / max(1, c.n):.0f} ms/frame, "
                                   f"{c.kb} KB")
            c.n, c.ms, c.t_report = 0, 0.0, now


def main():
    rclpy.init()
    node = UiVideo()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

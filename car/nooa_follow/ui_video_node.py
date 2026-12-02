"""車上的縮圖節點：把 ZED 的大張 JPEG 縮小再發，給網頁 UI 經 rosbridge 看（2026-12-02）。

為什麼：網頁直接拿 1920x1200 的 ZED 影像（每張約 0.7 MB）經 rosbridge 轉，rosbridge 是 Python、車上負載高時
處理不過來，送不出去的訊息堆在記憶體裡（跑了 22 小時漲到 20 GB），相機畫面剩 0.1 fps，agent 的連線也被拖斷。
這裡在車上先縮成 960 寬、JPEG 品質 70（每張約 50～60 KB），rosbridge 要搬的資料少十幾倍。

  /zed_48131268/zed_node/rgb/color/rect/image/compressed  →  /nooa_ui/front/compressed
沒有人訂閱輸出時不解碼（不吃 CPU）；最多 max_fps 張／秒。header 原樣保留（時間戳、frame）。

在 MIC 上啟動（uid 1000，跟 yolo_ros 一樣，FastDDS 共享記憶體才收得到）：
  docker exec -d -u 1000:1001 -e HOME=/tmp nooa-follow bash -c "source /opt/ros/humble/setup.bash && \\
    cd /work && python3 ui_video_node.py > /tmp/ui_video.log 2>&1"
參數（--ros-args -p）：input_topic、output_topic、width、quality、max_fps
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage


class UiVideo(Node):
    def __init__(self):
        super().__init__("nooa_ui_video")
        p = self.declare_parameter
        self.width = int(p("width", 960).value)
        self.quality = int(p("quality", 70).value)
        self.period = 1.0 / float(p("max_fps", 10.0).value)
        out = p("output_topic", "/nooa_ui/front/compressed").value
        self.pub = self.create_publisher(CompressedImage, out, qos_profile_sensor_data)
        self.create_subscription(CompressedImage,
                                 p("input_topic", "/zed_48131268/zed_node/rgb/color/rect/image/compressed").value,
                                 self.on_image, qos_profile_sensor_data)
        self.last = 0.0
        self.n, self.t_report, self.ms = 0, time.monotonic(), 0.0
        cv2.setNumThreads(1)                                  # 車上 CPU 已經很忙，別開 12 條執行緒

    def on_image(self, msg: CompressedImage):
        now = time.monotonic()
        if now - self.last < self.period or self.pub.get_subscription_count() == 0:
            return
        self.last = now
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
        self.pub.publish(out)
        self.ms += (time.perf_counter() - t0) * 1000
        self.n += 1
        if now - self.t_report > 30:
            self.get_logger().info(f"{self.n / (now - self.t_report):.1f} fps, {self.ms / max(1, self.n):.0f} ms/frame, "
                                   f"{len(out.data) // 1024} KB")
            self.n, self.ms, self.t_report = 0, 0.0, now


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

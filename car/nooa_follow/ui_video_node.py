"""車上的縮圖節點：把 ZED 的大張 JPEG 縮小再發，給網頁 UI 看（2026-12-02；12-08 加左右相機；12-09 改 HTTP MJPEG）。

為什麼：
  1. 原本 960 寬 q70 @ 10 fps × 3 顆經 rosbridge（Base64 JSON）要送 ~16 Mbps，公司 Wi-Fi 只有 ~1.1 Mbps 時
     rosbridge 會堆積爆記憶體、UI 掉到 1 fps、還拖吃車上 ~50% CPU 干擾 cuVSLAM。
  2. 2026-12-09 改為預設 960 寬、品質 60、最高 6 fps（IMREAD_REDUCED_COLOR_2 直接解成 960x600 免縮圖），
     並內建輕量 HTTP MJPEG（:8096，/stream/<name>、/snapshot/<name>、/health），只送最新 1 幀（drop-oldest），
     讓網頁 UI 直接走 HTTP 拿圖、完全不經 rosbridge。
  3. 相容舊路徑：如果仍有 ROS 訂閱者訂 /nooa_ui/<name>/compressed（例如 start_all.sh --check），依然會發。

  前 /zed_48131268/zed_node/rgb/color/rect/image/compressed  →  HTTP /stream/front（及 /nooa_ui/front/compressed）
  左 /zed_46097869/zed_node/rgb/color/rect/image/compressed  →  HTTP /stream/left（及 /nooa_ui/left/compressed）
  右 /zed_46029629/zed_node/rgb/color/rect/image/compressed  →  HTTP /stream/right（及 /nooa_ui/right/compressed）

省資源：某顆既沒有 HTTP 觀看者、也沒有 ROS 訂閱者超過 idle_s 秒，就連 ZED 的壓縮影像也取消訂閱。
ZED 驅動只在有人訂閱時才壓 JPEG，所以沒人看的相機完全不花力氣。有人連線後 0.5 秒內開始收。

參數（--ros-args -p）：cameras、width（960）、quality（60）、max_fps（6.0）、idle_s（10.0）、http_port（8096，0=關）
"""
from __future__ import annotations

import json
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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
        self.cond = threading.Condition()
        self.http_watchers = 0
        self.latest_jpeg: bytes | None = None
        self.seq = 0


class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _make_handler(node: "UiVideo"):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/health":
                cams = {}
                for c in node.cams:
                    with c.cond:
                        hw = c.http_watchers
                        seq = c.seq
                    cams[c.name] = {
                        "http_watchers": hw,
                        "ros_subs": c.pub.get_subscription_count(),
                        "subscribed": c.sub is not None,
                        "kb": c.kb,
                        "seq": seq,
                    }
                body = json.dumps({
                    "ok": True,
                    "width": node.width,
                    "quality": node.quality,
                    "max_fps": round(1.0 / node.period, 2),
                    "cameras": cams,
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if path.startswith("/snapshot/"):
                name = path[len("/snapshot/"):]
                c = node.cam_map.get(name)
                if c is None:
                    self.send_error(404, "unknown camera")
                    return
                with c.cond:
                    c.http_watchers += 1
                    try:
                        deadline = time.monotonic() + 3.0
                        while c.latest_jpeg is None and not node._stop.is_set():
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                break
                            c.cond.wait(timeout=min(0.5, rem))
                        jpg = c.latest_jpeg
                    finally:
                        c.http_watchers -= 1
                if jpg is None:
                    self.send_error(503, "no frame yet")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path.startswith("/stream/"):
                name = path[len("/stream/"):]
                c = node.cam_map.get(name)
                if c is None:
                    self.send_error(404, "unknown camera")
                    return
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.connection.settimeout(5.0)
                except OSError:
                    pass
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Connection", "close")
                self.end_headers()
                with c.cond:
                    c.http_watchers += 1
                last_seq = -1
                idle_since = time.monotonic()
                try:
                    while not node._stop.is_set():
                        with c.cond:
                            if c.seq == last_seq or c.latest_jpeg is None:
                                c.cond.wait(timeout=1.0)
                            if node._stop.is_set():
                                break
                            if c.seq == last_seq or c.latest_jpeg is None:
                                # 相機關閉／停幀時偵測對端是否已斷線，或無新幀超 10 秒主動結束，避免累積殭屍 thread
                                if time.monotonic() - idle_since > 10.0:
                                    break
                                try:
                                    r, _, _ = select.select([self.connection], [], [], 0.0)
                                    if r and not self.connection.recv(1, socket.MSG_PEEK):
                                        break
                                except OSError:
                                    break
                                continue
                            jpg = c.latest_jpeg
                            last_seq = c.seq
                            idle_since = time.monotonic()
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode()
                        )
                        self.wfile.write(header)
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                    pass
                finally:
                    with c.cond:
                        c.http_watchers -= 1
                return

            self.send_error(404, "not found")

    return Handler


class UiVideo(Node):
    def __init__(self):
        super().__init__("nooa_ui_video")
        p = self.declare_parameter
        self.width = int(p("width", 960).value)
        self.quality = int(p("quality", 60).value)
        self.period = 1.0 / max(0.2, float(p("max_fps", 6.0).value))
        self.idle_s = float(p("idle_s", 10.0).value)
        self.http_port = int(p("http_port", 8096).value)
        self._stop = threading.Event()
        self._httpd: _ReuseThreadingHTTPServer | None = None
        self.cams: list[Cam] = []
        self.cam_map: dict[str, Cam] = {}
        for spec in p("cameras", CAMERAS).value:
            name, topic = spec.split("=", 1)
            pub = self.create_publisher(CompressedImage, f"/nooa_ui/{name}/compressed", qos_profile_sensor_data)
            cam = Cam(name, topic, pub)
            self.cams.append(cam)
            self.cam_map[name] = cam
        cv2.setNumThreads(1)                                  # 車上 CPU 已經很忙，別開 12 條執行緒
        self.create_timer(0.5, self.check_watchers)
        if self.http_port > 0:
            self._httpd = _ReuseThreadingHTTPServer(("0.0.0.0", self.http_port), _make_handler(self))
            threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.5}, daemon=True).start()
            self.get_logger().info(
                f"HTTP MJPEG listening on 0.0.0.0:{self.http_port} "
                f"(width={self.width}, quality={self.quality}, max_fps={1.0 / self.period:.1f})"
            )
        self.get_logger().info("cameras: " + ", ".join(f"{c.name} <- {c.topic}" for c in self.cams))

    def _has_http(self, c: Cam) -> bool:
        with c.cond:
            return c.http_watchers > 0

    def check_watchers(self) -> None:
        """有人看（HTTP 或 ROS 訂閱）才訂閱 ZED 的壓縮影像；沒人看超過 idle_s 秒就取消（ZED 就不再壓這顆）。"""
        now = time.monotonic()
        for c in self.cams:
            if c.pub.get_subscription_count() > 0 or self._has_http(c):
                c.watched_at = now
                if c.sub is None:
                    c.sub = self.create_subscription(CompressedImage, c.topic, lambda m, c=c: self.on_image(c, m),
                                                     qos_profile_sensor_data)
                    c.n, c.ms, c.t_report = 0, 0.0, now
                    self.get_logger().info(f"{c.name}: someone is watching, subscribing {c.topic}")
            elif c.sub is not None and now - c.watched_at > self.idle_s:
                self.destroy_subscription(c.sub)
                c.sub = None
                with c.cond:
                    c.latest_jpeg = None
                self.get_logger().info(f"{c.name}: nobody watching for {self.idle_s:.0f} s, unsubscribed")

    def on_image(self, c: Cam, msg: CompressedImage) -> None:
        now = time.monotonic()
        if now - c.last < self.period:
            return
        has_ros = c.pub.get_subscription_count() > 0
        has_http = self._has_http(c)
        if not has_ros and not has_http:
            return
        c.last = now
        t0 = time.perf_counter()
        if self.width <= 480:
            flag = cv2.IMREAD_REDUCED_COLOR_4                 # 1920x1200 直接解成 480x300，省去 resize
        elif self.width <= 960:
            flag = cv2.IMREAD_REDUCED_COLOR_2
        else:
            flag = cv2.IMREAD_COLOR
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), flag)
        if img is None:
            return
        h, w = img.shape[:2]
        if w != self.width:
            img = cv2.resize(img, (self.width, round(h * self.width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        jpg = buf.tobytes()
        with c.cond:
            c.latest_jpeg = jpg
            c.seq += 1
            c.cond.notify_all()
        if has_ros:
            out = CompressedImage()
            out.header, out.format = msg.header, "jpeg"
            out.data = jpg
            c.pub.publish(out)
        c.ms += (time.perf_counter() - t0) * 1000
        c.n += 1
        c.kb = len(jpg) // 1024
        if now - c.t_report > 30:
            self.get_logger().info(f"{c.name}: {c.n / (now - c.t_report):.1f} fps, {c.ms / max(1, c.n):.0f} ms/frame, "
                                   f"{c.kb} KB")
            c.n, c.ms, c.t_report = 0, 0.0, now

    def shutdown_http(self) -> None:
        self._stop.set()
        for c in self.cams:
            with c.cond:
                c.cond.notify_all()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


def main():
    rclpy.init()
    node = UiVideo()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_http()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

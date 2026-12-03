"""在車上的 yolo_ros yolo_node.py 加「每秒最多處理幾張」（2026-12-03）。

原因：ZED 彩色 1920x1200 bgra8 每秒 15 張進來，yolo_node 每張都轉換、前處理、推論（約 43% CPU），
tracking_node（配對影像和偵測）跟著每張都跑（約 75%）。跟人用每秒 5～7 張就夠。
yolo_ros 4.7.1 沒有頻率參數，車上也沒有 topic_tools，所以在 image_cb 開頭依時間跳幀：
  環境變數 YOLO_MAX_RATE_HZ（start_yolo.sh 用 docker exec -e 帶入，預設 6；0 或沒設 = 不限）。
rclpy 在 callback 之前就反序列化整張圖，所以接收影像的成本省不到，省的是轉換、前處理、推論和追蹤。

只在 image_cb 的 `if self.enable:` 前面插幾行，不動車上原本的修改（TensorRT .to(device) 修正等）。
已經改過就不會再改；改之前備份成 yolo_node.py.orig-rate。

用法（車上，MIC 主機，要 Jordan 同意）：
  python3 ~/nooa_follow/patch_yolo_rate.py ~/nooa_follow/ws/src/yolo_ros/yolo_ros/yolo_ros/yolo_node.py
  ~/nooa_follow/start_yolo.sh stop && ~/nooa_follow/start_yolo.sh zed
yolo_ros 是 develop 安裝（egg-link），改 src 重啟就生效，不用 colcon build。
"""
import shutil
import sys
from pathlib import Path

MARK = "NOOA patch (2026-12-03): YOLO_MAX_RATE_HZ"
ANCHOR = '''        @param msg Image message to process
        """
        if self.enable:
'''
PATCH = '''        @param msg Image message to process
        """
        # NOOA patch (2026-12-03): YOLO_MAX_RATE_HZ — process at most this many images per second (0 = all).
        # The ZED publishes 15 Hz 1920x1200; following a person needs 5-7 Hz. Skipping here saves the
        # conversion, preprocessing, inference and the tracker downstream (not the image deserialization).
        import os as _os, time as _time
        _rate = float(_os.environ.get("YOLO_MAX_RATE_HZ", "0") or 0)
        if _rate > 0:
            _now = _time.monotonic()
            if _now - getattr(self, "_nooa_last_t", 0.0) < 1.0 / _rate:
                return
            self._nooa_last_t = _now
        if self.enable:
'''


def main(path: str) -> int:
    p = Path(path)
    src = p.read_text()
    if MARK in src:
        print(f"already patched: {p}")
        return 0
    if src.count(ANCHOR) != 1:
        print(f"anchor not found exactly once in {p}; not patching", file=sys.stderr)
        return 2
    backup = p.with_name(p.name + ".orig-rate")
    if not backup.exists():
        shutil.copy2(p, backup)
    p.write_text(src.replace(ANCHOR, PATCH, 1))
    print(f"patched {p} (backup {backup.name})")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    sys.exit(main(sys.argv[1]))

"""在車上的 yolo_ros detect_3d_node.py 加「只用軀幹那塊算深度」（2026-12-01）。

原因：yolo_ros 4.7.1 沒有 mask 時拿整個框的深度加權。人站在 3 m，框裡大半是後面的走道、反光地板、旁邊的紙箱，
人站著不動，距離卻在 1.9～4.1 m 之間跳，方向也從 -7° 漂到 -27°（跟到旁邊的紙箱）。
改法：只用腳那一塊（框的 55%～90% 高、中間 60% 寬）。鏡頭在膝蓋高度，人近的時候只看得到腳，所以用腳最穩
（Jordan 2026-12-01）。兩腳中間會看到後面的背景，所以這塊裡只留「最近的 20% 深度 + 0.4 m」以內的像素。
有效像素不到 30 個就照原本的算。

用法（車上，MIC 主機，要 Jordan 同意）：
  python3 ~/nooa_follow/patch_detect_3d_legs.py ~/nooa_follow/ws/src/yolo_ros/yolo_ros/yolo_ros/detect_3d_node.py
  ~/nooa_follow/start_yolo.sh stop && ~/nooa_follow/start_yolo.sh zed
會先備份成 detect_3d_node.py.orig；已經改過就不會再改。
"""
import shutil
import sys
from pathlib import Path

ANCHOR = "        # --- collect valid depth pixels after bbox/polygon mask ---"
PATCH = """        # NOOA patch (2026-12-01): no mask -> use only the legs window (55-90% height, middle 60% width),
        # keeping the nearest depths (20th percentile + 0.4 m) to drop the background seen between the legs.
        # The camera is at knee height, so legs are always in view. The whole box of a standing person at 3 m
        # is mostly background / shiny floor / nearby boxes; the weighted depth jumped 1.9-4.1 m standing still.
        if not detection.mask.data:
            hh, ww = roi_raw.shape[:2]
            win = np.zeros_like(valid)
            win[int(hh * 0.55):max(int(hh * 0.90), int(hh * 0.55) + 1),
                int(ww * 0.20):max(int(ww * 0.80), int(ww * 0.20) + 1)] = True
            legs = valid & win & np.isfinite(roi_raw)
            if np.count_nonzero(legs) >= 30:
                d = roi_raw[legs].astype(np.float64)
                near = np.percentile(d, 20) + 0.4 * float(self.depth_image_units_divisor)
                legs &= roi_raw <= near
                if np.count_nonzero(legs) >= 30:
                    valid = legs

"""


def main(path: str) -> None:
    p = Path(path)
    s = p.read_text()
    if "NOOA patch" in s:
        print("already patched")
        return
    if ANCHOR not in s:
        sys.exit("anchor not found; yolo_ros version changed?")
    backup = p.with_name(p.name + ".orig")
    if not backup.exists():
        shutil.copy2(p, backup)
    out = s.replace(ANCHOR, PATCH + ANCHOR, 1)
    compile(out, str(p), "exec")
    p.write_text(out)
    print(f"patched {p} (backup {backup})")


if __name__ == "__main__":
    main(sys.argv[1])

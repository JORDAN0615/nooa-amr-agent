"""實車：只看偵測模型本身（不經過 VLM、不動車）。

  uv run python -m robot.test.live_detectors                       # YOLO（人）
  uv run python -m robot.test.live_detectors "cardboard box" chair # YOLO ＋ DINO 找這些東西
  選項：--threshold 0.25（DINO 門檻）  --yolo-frames 5（讀幾張 YOLO 結果）

同一刻拍前方 ZED 的照片，把兩個模型的框畫上去：
  - YOLO（車上 yolo_ros，/yolo/detections，跟人用的）：綠框，標類別、分數、追蹤編號
  - Grounding DINO（perceptor.yaml detector.url，look_for 用的）：橘框，標名稱、分數
存到 runs/live_detectors/<時間>.jpg，並印出每個框。YOLO 讀幾張是因為它每張都可能不一樣（看穩不穩）。
"""
from __future__ import annotations

import asyncio
import base64
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from robot.ros2_backend import Ros2Backend

HOST = "mic-732@172.17.16.78"
OUT = Path("runs/live_detectors")
YOLO_RE = re.compile(r"class_name='([^']*)', score=([\d.]+), id='([^']*)', bbox=yolo_msgs\.msg\.BoundingBox2D\("
                     r"center=yolo_msgs\.msg\.Pose2D\(position=yolo_msgs\.msg\.Point2D\(x=([\d.]+), y=([\d.]+)\).*?"
                     r"size=yolo_msgs\.msg\.Vector2\(x=([\d.]+), y=([\d.]+)\)")


def yolo_frames(n: int) -> list[list[dict]]:
    """在車上 nooa-follow container 讀 n 張 /yolo/detections（uid 1000，FastDDS 共享記憶體）。"""
    cmd = ("docker exec -u 1000:1001 -e HOME=/tmp nooa-follow bash -c \"source /opt/ros/humble/setup.bash; "
           "source /work/ws/install/setup.bash; timeout 8 ros2 topic echo /yolo/detections "
           f"yolo_msgs/msg/DetectionArray --field detections 2>/dev/null | head -{n * 2}\"")
    out = subprocess.run(["ssh", "-o", "ConnectTimeout=5", HOST, cmd], capture_output=True, text=True,
                         timeout=30).stdout
    frames = []
    for block in out.split("\n---"):
        dets = [{"label": m[0], "score": float(m[1]), "id": m[2],
                 "box": [float(m[3]) - float(m[5]) / 2, float(m[4]) - float(m[6]) / 2,
                         float(m[3]) + float(m[5]) / 2, float(m[4]) + float(m[6]) / 2]}
                for m in YOLO_RE.findall(block)]
        if block.strip():
            frames.append(dets)
    return frames[:n]


def dino(url: str, image: Path, query: str, threshold: float) -> list[dict]:
    body = json.dumps({"image_b64": base64.b64encode(image.read_bytes()).decode(), "query": query,
                       "threshold": threshold}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/detect", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read())["boxes"]


async def main(args: list[str]) -> None:
    threshold, nframes, queries = 0.25, 5, []
    while args:
        a = args.pop(0)
        if a == "--threshold":
            threshold = float(args.pop(0))
        elif a == "--yolo-frames":
            nframes = int(args.pop(0))
        else:
            queries.append(a)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    async with Ros2Backend() as be:
        img = await be.snapshot(OUT / f"{stamp}_raw.jpg")
        url = be.cfg["object_nav"]["detector"]["url"]
    frames = await asyncio.to_thread(yolo_frames, nframes)

    im = Image.open(img).convert("RGB")
    d = ImageDraw.Draw(im)
    fs = max(16, im.width // 50)
    try:
        font = ImageFont.load_default(size=fs)
    except TypeError:
        font = ImageFont.load_default()

    print(f"照片 {img}（{im.width}x{im.height}）")
    print(f"\nYOLO（車上，門檻看 start_yolo.sh）：讀了 {len(frames)} 張")
    for i, f in enumerate(frames, 1):
        print(f"  第 {i} 張：" + ("（沒有）" if not f else "；".join(
            f"{x['label']} {x['score']:.2f} 編號 {x['id'] or '-'}" for x in f)))
    last = frames[-1] if frames else []
    for x in last:                                   # 畫最後一張
        d.rectangle(x["box"], outline=(0, 200, 0), width=4)
        d.text((x["box"][0] + 4, x["box"][1] + 4), f"YOLO {x['label']} {x['score']:.2f} #{x['id']}",
               fill=(0, 200, 0), font=font)

    for q in queries:
        t = time.monotonic()
        boxes = await asyncio.to_thread(dino, url, img, q, threshold)
        print(f"\nDINO「{q}」（門檻 {threshold}，{(time.monotonic() - t) * 1000:.0f} ms）：{len(boxes)} 個")
        for b in boxes:
            print(f"  {b['label']} {b['score']:.2f} 框 {[round(v) for v in b['box']]}")
            d.rectangle(b["box"], outline=(255, 140, 0), width=3)
            d.text((b["box"][0] + 4, b["box"][3] - fs - 6), f"DINO {b['label']} {b['score']:.2f}",
                   fill=(255, 140, 0), font=font)
    out = OUT / f"{stamp}.jpg"
    im.save(out)
    print(f"\n畫好的圖：{out}（綠 = YOLO 最後一張，橘 = DINO）")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))

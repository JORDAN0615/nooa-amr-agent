"""Grounding DINO 在真車照片上框不框得準（在 GPU 伺服器上跑，不在 Mac 上）。

python dino_eval.py <image> ...   → 每張圖 × 每個描述：所有框、分數、花多久，並存畫好框的圖 *_dino.jpg

正確位置是人工目測的大概值（1280x720），用來算「框中心有沒有落在水壺上」。
"""
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

TRUTH = {"20261127_093433_104_color.jpg": (675, 375, 708, 465),
         "20261127_093753_537_color.jpg": (562, 375, 580, 400)}
QUERIES = ["water bottle.", "bottle.", "water bottle on the floor."]
MODELS = ["IDEA-Research/grounding-dino-tiny", "IDEA-Research/grounding-dino-base"]
COLORS = ["red", "lime", "cyan", "yellow", "magenta"]


def post(proc, out, ids, size):
    try:
        return proc.post_process_grounded_object_detection(out, ids, threshold=0.25, text_threshold=0.25,
                                                           target_sizes=[size])[0]
    except TypeError:                                   # 舊版 transformers 的參數名稱
        return proc.post_process_grounded_object_detection(out, ids, box_threshold=0.25, text_threshold=0.25,
                                                           target_sizes=[size])[0]


def main(paths):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    report = []
    for mid in MODELS:
        proc = AutoProcessor.from_pretrained(mid)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to(dev).eval()
        for p in map(Path, paths):
            im = Image.open(p).convert("RGB")
            truth = TRUTH.get(p.name)
            draw_im = im.copy()
            d = ImageDraw.Draw(draw_im)
            if truth:
                d.rectangle(truth, outline="white", width=2)
            for qi, q in enumerate(QUERIES):
                inp = proc(images=im, text=q, return_tensors="pt").to(dev)
                with torch.no_grad():
                    model(**inp)                        # 暖機，第一次比較慢
                    torch.cuda.synchronize() if dev == "cuda" else None
                    t0 = time.perf_counter()
                    out = model(**inp)
                    torch.cuda.synchronize() if dev == "cuda" else None
                    dt = time.perf_counter() - t0
                r = post(proc, out, inp.input_ids, (im.height, im.width))
                labels = r.get("text_labels", r.get("labels"))
                boxes = []
                for b, s, l in sorted(zip(r["boxes"].tolist(), r["scores"].tolist(), labels), key=lambda t: -t[1]):
                    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    hit = bool(truth and truth[0] <= cx <= truth[2] and truth[1] <= cy <= truth[3])
                    boxes.append({"box": [round(v) for v in b], "score": round(s, 3), "label": l, "hit": hit})
                top = boxes[0] if boxes else None
                if top:
                    d.rectangle(top["box"], outline=COLORS[qi], width=3)
                report.append({"model": mid.split("/")[1], "image": p.name, "query": q, "ms": round(dt * 1000),
                               "top_hit": bool(top and top["hit"]), "boxes": boxes[:5]})
                print(json.dumps(report[-1], ensure_ascii=False))
            draw_im.save(p.with_name(p.stem + f"_{mid.split('-')[-1]}_dino.jpg"))
        del model
        torch.cuda.empty_cache() if dev == "cuda" else None
    Path("dino_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])

"""NanoOWL（OWL-ViT + TensorRT）在真車照片上框不框得準，跟 Grounding DINO 比（在 GPU 伺服器上跑）。

NanoOWL 自己建引擎要呼叫 Jetson 才有的 /usr/src/tensorrt/bin/trtexec；這裡改用 TensorRT Python API
從它匯出的 ONNX 建，結果一樣。在 AMR 上可以直接用 python -m nanoowl.build_image_encoder_engine。

python nanoowl_eval.py <image> ...
"""
import json
import os
import sys
import time
from pathlib import Path

import tensorrt as trt
import torch
from PIL import Image, ImageDraw
from nanoowl.owl_predictor import OwlPredictor

MODEL = "google/owlvit-base-patch32"
ENGINE = "nanoowl/data/owl_image_encoder_patch32.engine"
ONNX = "nanoowl/data/owl_image_encoder_patch32.onnx"
TRUTH = {"20261127_093433_104_color.jpg": (675, 375, 708, 465),
         "20261127_093753_537_color.jpg": (562, 375, 580, 400)}
QUERIES = [["a water bottle"], ["a bottle"]]


def build_engine():
    if os.path.exists(ENGINE):
        return
    OwlPredictor(MODEL).export_image_encoder_onnx(ONNX)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse_from_file(ONNX):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    cfg = builder.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    size = OwlPredictor(MODEL).image_size                  # 等同 trtexec --shapes=image:1x3xSxS
    prof = builder.create_optimization_profile()
    prof.set_shape("image", (1, 3, size, size), (1, 3, size, size), (1, 3, size, size))
    cfg.add_optimization_profile(prof)
    data = builder.build_serialized_network(net, cfg)
    Path(ENGINE).write_bytes(bytes(data))


def main(paths):
    t0 = time.perf_counter()
    build_engine()
    print(f"engine ready ({time.perf_counter() - t0:.0f} s)")
    pred = OwlPredictor(MODEL, image_encoder_engine=ENGINE)
    report = []
    for p in map(Path, paths):
        im = Image.open(p).convert("RGB")
        truth = TRUTH.get(p.name)
        draw = im.copy()
        d = ImageDraw.Draw(draw)
        if truth:
            d.rectangle(truth, outline="white", width=2)
        for qi, q in enumerate(QUERIES):
            enc = pred.encode_text(q)
            pred.predict(im, q, enc, threshold=0.02)          # 暖機
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = pred.predict(im, q, enc, threshold=0.02)
            torch.cuda.synchronize()
            ms = round((time.perf_counter() - t0) * 1000)
            boxes = []
            for b, s in sorted(zip(out.boxes.tolist(), out.scores.tolist()), key=lambda t: -t[1]):
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                hit = bool(truth and truth[0] <= cx <= truth[2] and truth[1] <= cy <= truth[3])
                boxes.append({"box": [round(v) for v in b], "score": round(s, 3), "hit": hit})
            if boxes:
                d.rectangle(boxes[0]["box"], outline=["red", "lime"][qi], width=3)
            report.append({"model": "nanoowl-owlvit-b32", "image": p.name, "query": q[0], "ms": ms,
                           "top_hit": bool(boxes and boxes[0]["hit"]), "any_hit": any(b["hit"] for b in boxes),
                           "boxes": boxes[:5]})
            print(json.dumps(report[-1], ensure_ascii=False))
        draw.save(p.with_name(p.stem + "_nanoowl.jpg"))
    Path("nanoowl_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])

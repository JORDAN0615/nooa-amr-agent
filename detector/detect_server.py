"""開放詞彙物體偵測服務：收一張 JPEG + 一句英文描述，回傳所有候選框。

跑在有 GPU 的機器上（現在是 sky，之後搬到 AMR 上，NOOA 只要改網址）：
    MODEL=IDEA-Research/grounding-dino-tiny PORT=8095 CUDA_VISIBLE_DEVICES=0 python detect_server.py

介面：
    GET  /health  → {"ok": true, "model": ..., "device": ...}
    POST /detect  body: {"image_b64": "<jpeg base64>", "query": "water bottle", "threshold": 0.25}
                  → {"boxes": [{"box": [x1, y1, x2, y2], "score": 0.44, "label": "water bottle"}, ...],
                     "width": 1280, "height": 720, "ms": 130, "model": ...}
框是原圖像素；分數由高到低。只回答「看到什麼」，不做任何決定：選哪一個、能不能走過去由 NOOA 那邊決定。

沒有認證，只能開在公司內網（跟 rosbridge 一樣）。一次只處理一張（GPU 上加鎖）。
"""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL = os.environ.get("MODEL", "IDEA-Research/grounding-dino-tiny")
PORT = int(os.environ.get("PORT", "8095"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_BODY = 8 * 1024 * 1024

proc = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).to(DEVICE).eval()
lock = threading.Lock()


def detect(image: Image.Image, query: str, threshold: float) -> list[dict]:
    text = query.strip().lower().rstrip(".") + "."        # Grounding DINO 要小寫、句點結尾
    inp = proc(images=image, text=text, return_tensors="pt").to(DEVICE)
    with lock, torch.no_grad():
        out = model(**inp)
    size = [(image.height, image.width)]
    try:
        r = proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=threshold,
                                                        text_threshold=threshold, target_sizes=size)[0]
    except TypeError:                                       # 舊版 transformers 的參數名稱
        r = proc.post_process_grounded_object_detection(out, inp.input_ids, box_threshold=threshold,
                                                        text_threshold=threshold, target_sizes=size)[0]
    labels = r.get("text_labels", r.get("labels"))
    boxes = [{"box": [round(v, 1) for v in b], "score": round(s, 3), "label": str(l)}
             for b, s, l in zip(r["boxes"].tolist(), r["scores"].tolist(), labels)]
    return sorted(boxes, key=lambda b: -b["score"])


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "model": MODEL, "device": DEVICE})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/detect":
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_BODY:
            return self._send(413, {"error": f"body must be 1..{MAX_BODY} bytes"})
        try:
            req = json.loads(self.rfile.read(n))
            image = Image.open(io.BytesIO(base64.b64decode(req["image_b64"]))).convert("RGB")
            query = str(req["query"])[:200]
            threshold = float(req.get("threshold", 0.25))
        except Exception as e:
            return self._send(400, {"error": f"bad request: {e!r}"})
        t0 = time.perf_counter()
        try:
            boxes = detect(image, query, threshold)
        except Exception as e:
            return self._send(500, {"error": repr(e)})
        self._send(200, {"boxes": boxes, "width": image.width, "height": image.height,
                         "ms": round((time.perf_counter() - t0) * 1000), "model": MODEL})

    def log_message(self, fmt, *args):
        print(f"[detect] {self.address_string()} {fmt % args}", flush=True)


if __name__ == "__main__":
    print(f"[detect] {MODEL} on {DEVICE}, http://0.0.0.0:{PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

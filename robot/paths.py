"""專案根目錄（2026-12-03）。

記憶庫、排程庫、agent 紀錄這些「之後要讀回來的資料」一律放在專案根目錄下（perceptor.yaml 寫的 runs/... 是相對
專案根目錄，不是相對「從哪個目錄啟動」）。沒有參數可以改到別處；測試要用乾淨的資料就把整個專案複製一份來跑
（robot/test/e2e_schedule_patrol.py）。
"""
from __future__ import annotations

import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def project_path(p: str | Path) -> Path:
    """相對路徑接在專案根目錄下（runs/memory → <專案>/runs/memory）；絕對路徑照用。"""
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p


def stamp() -> str:
    """檔名用的時間（到毫秒）：20261207_101530_123。以前只到秒，同一秒拍兩張會互蓋。"""
    t = time.time()
    return time.strftime("%Y%m%d_%H%M%S", time.localtime(t)) + f"_{int(t * 1000) % 1000:03d}"

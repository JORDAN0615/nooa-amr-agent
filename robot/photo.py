"""照片檢查：車上傳來的照片能不能用（2026-12-07）。

車上偶爾拍到結尾被截斷的 JPEG（傳輸中斷）。壞照片不能存進記憶、也不能送給模型（模型伺服器會整個拒絕）。
以前用 PIL 的 im.load() 檢查，但畫框、並排的程式為了照樣能畫，把 PIL 的全域設定
ImageFile.LOAD_TRUNCATED_IMAGES 設成 True；設過一次之後，整個程式的 im.load() 都不再對截斷的 JPEG 報錯，
壞照片照樣被存起來。所以：
- photo_problem() 直接看檔案內容（JPEG 要有結尾標記 FFD9），不受那個全域設定影響；
- 要容忍截斷、照樣畫圖時用 tolerate_truncated()，用完把設定還原。
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

_JPEG_START, _JPEG_END = b"\xff\xd8", b"\xff\xd9"


def photo_problem(path: str | Path) -> str | None:
    """照片能用就回傳 None；不能用就回傳原因（給模型或操作員看的英文）。"""
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as e:
        return f"the photo {p.name} cannot be read ({e})"
    if len(data) < 64:
        return f"the photo {p.name} is empty ({len(data)} bytes)"
    if data[:2] == _JPEG_START and _JPEG_END not in data[-32:]:
        return f"the photo {p.name} is cut off (the JPEG has no end marker; the transfer was interrupted)"
    from PIL import Image
    try:
        with Image.open(p) as im:
            im.load()
    except Exception as e:
        return f"the photo {p.name} could not be decoded ({e})"
    return None


@contextmanager
def tolerate_truncated():
    """這段程式裡 PIL 照樣讀截斷的 JPEG（缺的部分填灰）；離開後還原，不影響別的地方。"""
    from PIL import ImageFile
    before = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        yield
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = before

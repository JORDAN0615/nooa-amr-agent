"""網頁 UI 的相機：前、左、右三顆，只有瀏覽器開著網頁時才訂閱（2026-12-08）。

沒人看時 server 不訂閱車上的縮圖 topic，車上 ui_video_node 就會取消 ZED 的壓縮影像，ZED 不用一直壓 JPEG。
1. 沒有瀏覽器：只訂閱 YOLO 框，不訂閱相機
2. 開了網頁：1～2 秒內訂閱前、左、右三顆，畫面轉給瀏覽器
3. 網頁關掉超過 camera_idle_s 秒：取消三顆相機（YOLO 框照樣訂閱）；再打開又訂閱回來

假 rosbridge，不連車、不連模型。執行：uv run python -m robot.test.test_ui_cameras
"""
import asyncio
import base64
import io
from types import SimpleNamespace

from PIL import Image as PImage

from robot.fake_rosbridge import serve

PORT = 9247
URL = f"ws://127.0.0.1:{PORT}"


def subs(fake) -> set:
    return set().union(*fake.clients.values()) if fake.clients else set()


async def wait_for(cond, timeout=6.0):
    for _ in range(int(timeout / 0.1)):
        if cond():
            return True
        await asyncio.sleep(0.1)
    return cond()


async def main():
    from frontend.server import App
    fake, server, task = await serve(PORT)
    a = App(SimpleNamespace(dry_run=True, url=URL))
    a.cfg["camera_idle_s"] = 1.5
    cams = {c["id"]: c["topic"] for c in a.cfg["cameras"] if c.get("enabled")}
    assert set(cams) == {"front", "left", "right"}, cams
    assert cams["left"] == "/nooa_ui/left/compressed" and cams["right"] == "/nooa_ui/right/compressed", cams
    sent = []
    a.hub.broadcast = lambda m: sent.append(m)
    loop = asyncio.ensure_future(a.cam_link_loop())
    shower = asyncio.ensure_future(a.camera_loop())
    try:
        # 1. 沒有瀏覽器
        assert await wait_for(lambda: a.cfg["yolo_topic"] in subs(fake)), subs(fake)
        await asyncio.sleep(1.5)
        assert not (set(cams.values()) & subs(fake)), subs(fake)
        print("  ✅ 沒有瀏覽器開著網頁：只訂閱 YOLO 框，前、左、右相機都不訂閱")

        # 2. 開了網頁
        a.hub.clients.add(object())
        assert await wait_for(lambda: set(cams.values()) <= subs(fake)), subs(fake)
        buf = io.BytesIO()
        PImage.new("RGB", (960, 600), (20, 90, 160)).save(buf, "JPEG")
        jpeg = base64.b64encode(buf.getvalue()).decode()
        for ws, topics in fake.clients.items():
            if cams["left"] in topics:
                for cam in ("left", "right"):
                    await ws.send('{"op": "publish", "topic": "%s", "msg": {"format": "jpeg", "data": "%s"}}'
                                  % (cams[cam], jpeg))
        assert await wait_for(lambda: {m["cam"] for m in sent if m.get("type") == "frame"} >= {"left", "right"}), \
            [m.get("cam") for m in sent]
        f = next(m for m in sent if m.get("type") == "frame" and m["cam"] == "left")
        assert (f["w"], f["h"]) == (960, 600), f
        print("  ✅ 開了網頁：訂閱前、左、右三顆，左右的畫面照原樣（車上已縮成 960 寬）轉給瀏覽器")

        # 3. 網頁關掉
        a.hub.clients.clear()
        assert await wait_for(lambda: not (set(cams.values()) & subs(fake))), subs(fake)
        assert a.cfg["yolo_topic"] in subs(fake), subs(fake)
        a.hub.clients.add(object())
        assert await wait_for(lambda: set(cams.values()) <= subs(fake)), subs(fake)
        print("  ✅ 網頁關掉超過 camera_idle_s 秒：取消三顆相機、YOLO 框照樣收；再打開又訂閱回來")
    finally:
        loop.cancel()
        shower.cancel()
        task.cancel()
        server.close()
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

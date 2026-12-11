"""網頁 UI 的相機：前、左、右三顆，只有瀏覽器開著網頁時才收影像（2026-12-08；12-09 改預設走 HTTP MJPEG）。

1. HTTP MJPEG 模式（預設，不經 rosbridge）：
   - 沒有瀏覽器：只訂閱 YOLO 框，不開 HTTP 串流、rosbridge 不訂閱相機
   - 開了網頁：開 HTTP MJPEG 串流收前、左、右三顆（480x300），rosbridge 依然不訂閱任何相機 topic
   - 網頁關掉超過 camera_idle_s 秒：關掉 HTTP 串流（車上 ui_video_node 跟著停壓 JPEG）；再打開又連回來
2. rosbridge 備援模式（video_http_port=0 或車上未開 HTTP 端點）：
   - 維持原有「有瀏覽器才經 rosbridge 訂閱、關掉就取消」行為。

假 rosbridge + 假 HTTP MJPEG，不連車、不連模型。執行：uv run python -m robot.test.test_ui_cameras
"""
import asyncio
import base64
import io
from types import SimpleNamespace

from aiohttp import web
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


async def test_http_mjpeg(fake):
    from frontend.server import App
    buf = io.BytesIO()
    PImage.new("RGB", (960, 600), (20, 90, 160)).save(buf, "JPEG")
    jpg = buf.getvalue()
    active_streams: set[str] = set()

    async def handle_health(_req):
        return web.json_response({"ok": True})

    async def handle_stream(req):
        cam = req.match_info["cam"]
        resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame"})
        await resp.prepare(req)
        active_streams.add(cam)
        try:
            header = (
                b"--frame\r\nContent-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpg)}\r\n\r\n".encode()
            )
            while True:
                await resp.write(header + jpg + b"\r\n")
                await asyncio.sleep(0.2)
        except (asyncio.CancelledError, ConnectionResetError, Exception):
            pass
        finally:
            active_streams.discard(cam)
        return resp

    mjpeg_app = web.Application()
    mjpeg_app.router.add_get("/health", handle_health)
    mjpeg_app.router.add_get("/stream/{cam}", handle_stream)
    runner = web.AppRunner(mjpeg_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    http_port = site._server.sockets[0].getsockname()[1]

    a = App(SimpleNamespace(dry_run=True, url=URL))
    a.cfg["camera_idle_s"] = 1.5
    a.cfg["video_http_port"] = http_port
    cams = {c["id"]: c["topic"] for c in a.cfg["cameras"] if c.get("enabled")}
    sent = []
    a.hub.broadcast = lambda m: sent.append(m)
    loop = asyncio.ensure_future(a.cam_link_loop())
    shower = asyncio.ensure_future(a.camera_loop())
    try:
        # 1. 沒有瀏覽器：只訂 YOLO，不開 HTTP 串流、rosbridge 不訂相機
        assert await wait_for(lambda: a.cfg["yolo_topic"] in subs(fake)), subs(fake)
        await asyncio.sleep(0.5)
        assert not active_streams, active_streams
        assert not (set(cams.values()) & subs(fake)), subs(fake)
        print("  ✅ HTTP MJPEG 沒有瀏覽器：只訂 YOLO，不開串流、rosbridge 不訂相機")

        # 2. 開了網頁：開三路 HTTP MJPEG，收到 480x300 畫面，rosbridge 仍零相機訂閱
        a.hub.clients.add(object())
        assert await wait_for(lambda: active_streams == {"front", "left", "right"}), active_streams
        assert await wait_for(lambda: {m["cam"] for m in sent if m.get("type") == "frame"} >= {"front", "left", "right"})
        assert not (set(cams.values()) & subs(fake)), f"rosbridge 不該訂相機：{subs(fake)}"
        f = next(m for m in sent if m.get("type") == "frame" and m["cam"] == "left")
        assert (f["w"], f["h"]) == (960, 600), f
        print("  ✅ HTTP MJPEG 開了網頁：三路直連收到 960x600 畫面，rosbridge 零相機流量")

        # 3. 網頁關掉：超過 camera_idle_s 秒關掉三路 HTTP 串流
        a.hub.clients.clear()
        assert await wait_for(lambda: not active_streams), active_streams
        assert a.cfg["yolo_topic"] in subs(fake), subs(fake)
        print("  ✅ HTTP MJPEG 網頁關掉：關掉三路 HTTP 串流（車上停壓 JPEG），YOLO 框照樣收")
    finally:
        loop.cancel()
        shower.cancel()
        await asyncio.gather(loop, shower, return_exceptions=True)
        await runner.cleanup()


async def test_rosbridge_fallback(fake):
    from frontend.server import App
    a = App(SimpleNamespace(dry_run=True, url=URL))
    a.cfg["camera_idle_s"] = 1.5
    a.cfg["video_http_port"] = 0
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
        print("  ✅ rosbridge 備援沒有瀏覽器：只訂閱 YOLO 框，前、左、右相機都不訂閱")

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
        print("  ✅ rosbridge 備援開了網頁：訂閱前、左、右三顆，畫面照原樣（960x600）轉給瀏覽器")

        # 3. 網頁關掉
        a.hub.clients.clear()
        assert await wait_for(lambda: not (set(cams.values()) & subs(fake))), subs(fake)
        assert a.cfg["yolo_topic"] in subs(fake), subs(fake)
        a.hub.clients.add(object())
        assert await wait_for(lambda: set(cams.values()) <= subs(fake)), subs(fake)
        print("  ✅ rosbridge 備援網頁關掉：取消三顆相機、YOLO 框照樣收；再打開又訂閱回來")
    finally:
        loop.cancel()
        shower.cancel()
        await asyncio.gather(loop, shower, return_exceptions=True)


async def test_browser_mjpeg_endpoint(fake):
    """瀏覽器改走 /stream/{cam} 原生 MJPEG，/ws?video=mjpeg 不再收到 base64 frame，避免打字 lag。"""
    import aiohttp

    from frontend.server import App, build_app

    buf = io.BytesIO()
    PImage.new("RGB", (960, 600), (40, 120, 80)).save(buf, "JPEG")
    jpg = buf.getvalue()

    async def handle_health(_req):
        return web.json_response({"ok": True})

    async def handle_stream(req):
        resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame"})
        await resp.prepare(req)
        try:
            header = (
                b"--frame\r\nContent-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpg)}\r\n\r\n".encode()
            )
            while True:
                await resp.write(header + jpg + b"\r\n")
                await asyncio.sleep(0.15)
        except (asyncio.CancelledError, ConnectionResetError, Exception):
            pass
        return resp

    up_app = web.Application()
    up_app.router.add_get("/health", handle_health)
    up_app.router.add_get("/stream/{cam}", handle_stream)
    up_runner = web.AppRunner(up_app)
    await up_runner.setup()
    up_site = web.TCPSite(up_runner, "127.0.0.1", 0)
    await up_site.start()
    up_port = up_site._server.sockets[0].getsockname()[1]

    a = App(SimpleNamespace(dry_run=True, url=URL))
    a.on_log = lambda *parts: None
    a.cfg["camera_idle_s"] = 1.5
    a.cfg["video_http_port"] = up_port
    ui_runner = web.AppRunner(build_app(a))
    await ui_runner.setup()
    ui_site = web.TCPSite(ui_runner, "127.0.0.1", 0)
    await ui_site.start()
    ui_port = ui_site._server.sockets[0].getsockname()[1]
    base = f"http://127.0.0.1:{ui_port}"

    loop = asyncio.ensure_future(a.cam_link_loop())
    shower = asyncio.ensure_future(a.camera_loop())
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(f"{base}/stream/nope") as r404:
                assert r404.status == 404, r404.status
            async with http.ws_connect(f"{base}/ws?video=mjpeg") as ws:
                hello = await ws.receive_json(timeout=5)
                assert hello["type"] == "hello" and hello["config"]["video_transport"] == "mjpeg", hello
                # 經 /stream/front 讀取原生 MJPEG 畫面
                async with http.get(f"{base}/stream/front") as r:
                    assert r.status == 200 and "multipart/x-mixed-replace" in r.headers["Content-Type"], r.headers
                    chunk = await asyncio.wait_for(r.content.read(8192), timeout=5)
                    assert b"--frame\r\n" in chunk and b"\xff\xd8" in chunk, chunk[:120]
                # 同時在 /ws?video=mjpeg 上不應收到任何 base64 frame
                ws_frames = []
                deadline = asyncio.get_event_loop().time() + 0.6
                while asyncio.get_event_loop().time() < deadline:
                    try:
                        m = await ws.receive_json(timeout=0.15)
                        if m.get("type") == "frame":
                            ws_frames.append(m)
                    except asyncio.TimeoutError:
                        break
                assert not ws_frames, f"/ws?video=mjpeg 不該收到 base64 frame：{len(ws_frames)}"
                assert a._cam_meta().get("front", {}).get("src_w") == 960, a._cam_meta()
        print("  ✅ /stream/{cam} 原生 MJPEG 正常吐 JPEG，且 /ws?video=mjpeg 零 base64 影像流量")
    finally:
        await a.stop()
        loop.cancel()
        shower.cancel()
        await asyncio.gather(loop, shower, return_exceptions=True)
        await ui_runner.cleanup()
        await up_runner.cleanup()


async def main():
    fake, server, task = await serve(PORT)
    try:
        await test_http_mjpeg(fake)
        await test_rosbridge_fallback(fake)
        await test_browser_mjpeg_endpoint(fake)
    finally:
        task.cancel()
        server.close()
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

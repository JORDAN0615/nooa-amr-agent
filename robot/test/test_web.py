"""網頁 UI server 只給本機（或同網段用 IP 開）的頁面用（2026-12-07）。

1. Host 不是 IP、localhost、*.local：拒絕（擋 DNS rebinding：惡意網域解析到 127.0.0.1 再來讀）。
2. /ws：瀏覽器帶的 Origin 跟網址不同（別的網站的頁面）就拒絕；同一個網址、或不是瀏覽器（沒有 Origin）照常。
   以前 Mac 上任何一個網頁都能連 ws://127.0.0.1:8765/ws 下指令開車。
3. /runs 只給照片；memory.db、schedules.db、agent 紀錄、跑出 runs/ 的路徑都 404。
4. /ws 收到奇怪的訊息（text 是 null、不是物件）不會讓這條連線掛掉；關掉後不留在廣播名單裡。

不連車、不連模型（App 不啟動）。執行：uv run python -m robot.test.test_web
"""
import asyncio
import json
import shutil
from types import SimpleNamespace

import aiohttp
from aiohttp import web
from PIL import Image as PImage

from robot.paths import ROOT

PORT = 9246
BASE = f"http://127.0.0.1:{PORT}"
OUT = ROOT / "runs" / "test_web"


async def get(http, path, host=None):
    async with http.get(BASE + path, headers={"Host": host} if host else None) as r:
        return r.status, await r.read()


async def main():
    from frontend.server import App, build_app
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    PImage.new("RGB", (32, 24), (10, 120, 200)).save(OUT / "look.jpg")
    (OUT / "memory.db").write_bytes(b"SQLite format 3\0 secret rows")
    (OUT / "agent.jsonl").write_text('{"request": "x"}\n')

    a = App(SimpleNamespace(dry_run=True, url="ws://127.0.0.1:1"))
    a.on_log = lambda *parts: None
    runner = web.AppRunner(build_app(a))
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", PORT).start()
    try:
        async with aiohttp.ClientSession() as http:
            # 1. Host
            for host in (f"127.0.0.1:{PORT}", f"localhost:{PORT}", f"172.17.16.20:{PORT}", f"jordan-mac.local:{PORT}",
                         f"[::1]:{PORT}"):
                st, _ = await get(http, "/", host)
                assert st == 200, (host, st)
            for host in (f"evil.example.com:{PORT}", f"127.0.0.1.nip.io:{PORT}"):
                st, body = await get(http, "/", host)
                assert st == 403, (host, st)
            st, _ = await get(http, "/runs/test_web/look.jpg", f"evil.example.com:{PORT}")
            assert st == 403
            print("  ✅ Host 是 IP、localhost、*.local 才開；網域名稱（DNS rebinding）一律 403")

            # 2. /ws 的 Origin
            for origin in ("http://evil.example.com", f"http://evil.example.com:{PORT}", "null"):
                try:
                    await http.ws_connect(BASE + "/ws", origin=origin)
                    raise AssertionError(f"Origin {origin} 應該被拒絕")
                except aiohttp.WSServerHandshakeError as e:
                    assert e.status == 403, (origin, e.status)
            for origin in (BASE, None):
                async with http.ws_connect(BASE + "/ws", origin=origin) as ws:
                    hello = await ws.receive_json(timeout=5)
                    assert hello["type"] == "hello", hello
            print("  ✅ /ws：別的網站的頁面（Origin 不同）403；本機頁面、非瀏覽器照常連")

            # 3. /runs 只給照片
            st, body = await get(http, "/runs/test_web/look.jpg")
            assert st == 200 and body[:2] == b"\xff\xd8", st
            for path in ("/runs/test_web/memory.db", "/runs/test_web/agent.jsonl", "/runs/test_web/nope.jpg",
                         "/runs/memory/memory.db", "/runs/schedules.db", "/runs/test_web/%2e%2e/%2e%2e/pyproject.toml",
                         "/runs/..%2fpyproject.toml"):
                st, _ = await get(http, path)
                assert st == 404, (path, st)
            print("  ✅ /runs 只給照片；資料庫、紀錄檔、跑出 runs/ 的路徑 404")

            # 4. 奇怪的訊息
            async with http.ws_connect(BASE + "/ws") as ws:
                await ws.receive_json(timeout=5)
                for bad in ({"type": "prompt", "text": None}, {"type": "prompt", "text": 3}, [1, 2], "x", None):
                    await ws.send_str(json.dumps(bad))
                await ws.send_json({"type": "prompt", "text": "你好"})
                while True:
                    m = await ws.receive_json(timeout=5)
                    if m["type"] == "busy":
                        break
                assert "還在啟動" in m["text"], m                  # agent 沒啟動：照常回應，連線沒掛
                assert len(a.hub.clients) == 1
            for _ in range(20):
                if not a.hub.clients:
                    break
                await asyncio.sleep(0.05)
            assert not a.hub.clients, "關掉的連線不留在廣播名單"
            print("  ✅ /ws 收到 text=null、不是物件的訊息照常處理下一則；關掉後不留在廣播名單")
    finally:
        await runner.cleanup()
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

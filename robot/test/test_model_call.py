"""叫模型的時間上限：時間到、被停掉時，送出去的請求要真的斷掉，不留著佔 DeepSeek（2026-12-03）。

不連 DeepSeek：本機開一個假的 OpenAI 相容 server，收到請求就一直不回，記下連線什麼時候斷。
用真的 nooa client 和真的 SceneDescriber（跟巡檢描述照片同一條路）。
執行：uv run python -m robot.test.test_model_call
"""
import asyncio
import contextvars
import time
from pathlib import Path

from aiohttp import web

from nooa import Image
from nooa.unifiedllm import get_llm_client

from robot.memory import SceneDescriber
from robot.model_call import _CALL, cancel_calls, model_call

PORT = 9241
PHOTO = Path(__file__).parent / "data" / "front_view.jpg"


class SlowServer:
    """收到請求就一直不回（最多 hold_s 秒）；記下每個請求的開始時間和連線斷掉的時間。"""

    def __init__(self, hold_s: float = 30.0):
        self.hold_s = hold_s
        self.reqs: list[dict] = []

    async def handle(self, request: web.Request) -> web.StreamResponse:
        r = {"start": time.monotonic(), "closed": None}
        self.reqs.append(r)
        await request.read()
        try:
            while time.monotonic() - r["start"] < self.hold_s:
                tr = request.transport
                if tr is None or tr.is_closing():
                    break
                await asyncio.sleep(0.02)
        finally:
            r["closed"] = time.monotonic()
        return web.json_response({"error": {"message": "too slow"}}, status=500)

    def open_count(self) -> int:
        return sum(r["closed"] is None for r in self.reqs)


def describe(llm) -> "asyncio.Future":
    return SceneDescriber(llm=llm).describe(Image.from_file(str(PHOTO)), "meeting_204", "0°", "")


async def main():
    srv = SlowServer()
    app = web.Application()
    app.router.add_post("/v1/chat/completions", srv.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", PORT).start()
    llm = get_llm_client("openai/slow-test", api_base=f"http://127.0.0.1:{PORT}/v1", api_key="x")
    try:
        # 1. 以前的做法（asyncio.wait_for）：逾時後請求還開著（nooa 用 shield 包住）——這就是要修的問題
        mark = object()
        ctx = contextvars.copy_context()
        ctx.run(_CALL.set, mark)

        async def old_way():
            return await asyncio.wait_for(describe(llm), 1.0)
        t = asyncio.get_running_loop().create_task(old_way(), context=ctx)
        try:
            await t
            raise AssertionError("should time out")
        except asyncio.TimeoutError:
            pass
        await asyncio.sleep(2.0)
        assert len(srv.reqs) == 1 and srv.open_count() == 1, (srv.reqs, "以前：逾時 2 s 後請求應該還開著")
        cancel_calls(mark)                                       # 收拾掉
        await asyncio.sleep(0.5)
        assert srv.open_count() == 0
        print("  ✅ 以前（asyncio.wait_for）：agent 放棄了，請求還一直開著佔 server")

        # 2. model_call：時間到 → TimeoutError，請求馬上斷掉，nooa 也沒有再送一次
        srv.reqs.clear()
        t0 = time.monotonic()
        try:
            await model_call(describe(llm), 1.0)
            raise AssertionError("should time out")
        except asyncio.TimeoutError:
            pass
        waited = time.monotonic() - t0
        await asyncio.sleep(0.3)
        assert 0.9 < waited < 1.5, waited
        assert len(srv.reqs) == 1 and srv.reqs[0]["closed"] is not None, srv.reqs
        assert srv.reqs[0]["closed"] - t0 < 1.5, ("逾時後馬上斷", srv.reqs[0]["closed"] - t0)
        await asyncio.sleep(3.0)
        assert len(srv.reqs) == 1, ("逾時後不該再送（nooa 會重試逾時的請求）", len(srv.reqs))
        print(f"  ✅ model_call 時間到：{waited:.1f} s 丟 TimeoutError，請求同時斷掉，之後沒有再送")

        # 3. 操作員按「停」（這句話被取消）：請求也斷掉
        srv.reqs.clear()
        task = asyncio.ensure_future(model_call(describe(llm), 30.0))
        while not srv.reqs:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.3)
        t0 = time.monotonic()
        task.cancel()
        try:
            await task
            raise AssertionError("should be cancelled")
        except asyncio.CancelledError:
            pass
        await asyncio.sleep(0.3)
        assert srv.reqs[0]["closed"] is not None and srv.reqs[0]["closed"] - t0 < 0.5, srv.reqs
        print("  ✅ 按停：請求馬上斷掉")

        # 4. 同時兩個（巡檢時兩張照片一起描述）：一個逾時只斷自己的，另一個照樣在等
        srv.reqs.clear()
        short = asyncio.ensure_future(model_call(describe(llm), 1.0))
        long = asyncio.ensure_future(model_call(describe(llm), 2.5))
        r1, r2 = await asyncio.gather(short, long, return_exceptions=True)
        assert isinstance(r1, asyncio.TimeoutError) and isinstance(r2, asyncio.TimeoutError), (r1, r2)
        await asyncio.sleep(0.3)
        ends = sorted(r["closed"] - r["start"] for r in srv.reqs)
        assert len(ends) == 2 and ends[0] < 1.5 and 2.3 < ends[1] < 3.0, ends
        print(f"  ✅ 同時兩個：各自在自己的時間斷（{ends[0]:.1f} s、{ends[1]:.1f} s），不會互相砍")

        # 5. 時間內回來：照常回傳結果，什麼都不取消
        async def quick():
            await asyncio.sleep(0.05)
            return 42
        assert await model_call(quick(), 1.0) == 42
        assert srv.open_count() == 0
        print("  ✅ 時間內回來：照常回傳")
        print("全部通過")
    finally:
        await llm.aclose()
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())

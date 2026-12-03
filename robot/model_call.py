"""叫模型（DeepSeek）時的時間上限：時間到或被「停」掉時，送出去的請求要真的斷掉（2026-12-03）。

為什麼要這個：nooa 送 HTTP 請求時用 asyncio.shield 包住，外面 asyncio.wait_for 逾時只是「不等了」，請求本身
會一直跑到 nooa 自己的上限（600 s）。DeepSeek 那台是共用的、只有 2 個 slot，被放棄的請求還佔著一個 slot，
下一步或重試又去搶（2026-12-03 下午三次逾時就是每 60 s 疊一個上去）。DeepSeek 在連線斷掉時會立刻停掉那個請求
（實測 finish=cancel），所以這裡負責把連線斷掉。

做法（只用 asyncio）：每次叫模型在一個新的 task 裡跑，這個 task 帶一個專屬的 context 標記；nooa 在裡面開的
請求 task 會繼承同一個標記。時間到、被取消、或出錯時，把帶這個標記、還沒結束的 task 全部取消（連線就斷了）。
"""
from __future__ import annotations

import asyncio
import contextvars
from typing import Any, Awaitable

_CALL: contextvars.ContextVar[object | None] = contextvars.ContextVar("nooa_lab_model_call", default=None)


async def model_call(aw: Awaitable[Any], timeout_s: float) -> Any:
    """等模型回答最多 timeout_s 秒（逾時丟 TimeoutError）；沒等到就把這次送出的請求全部斷掉。"""
    mark = object()
    ctx = contextvars.copy_context()
    ctx.run(_CALL.set, mark)
    task = asyncio.get_running_loop().create_task(_run(aw), context=ctx)
    ok = False
    try:
        out = await asyncio.wait_for(task, timeout_s)
        ok = True
        return out
    finally:
        if not ok:
            cancel_calls(mark, keep=task)


async def _run(aw: Awaitable[Any]) -> Any:
    return await aw


def cancel_calls(mark: object, keep: asyncio.Task | None = None) -> int:
    """取消帶 mark 標記、還沒結束的 task（nooa 送出的 HTTP 請求）；回傳取消了幾個。"""
    n = 0
    for t in asyncio.all_tasks():
        if t is not keep and not t.done() and t.get_context().get(_CALL) is mark:
            t.cancel()
            n += 1
    return n

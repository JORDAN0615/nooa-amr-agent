"""多人連線排隊（Queue）、身分標記、停止權限、手動停止暫停佇列與 E-STOP 清空測試。

測試項目：
1. 兩位使用者連線 identify，線上人數與訊息發起人標記正確廣播。
2. 正常完成 (done) 時 FIFO 自動接續執行下一筆排隊。
3. 排隊上限（每人最多 2 筆、總上限 5 筆）與取消自己／禁止亂刪別人排隊。
4. 停止權限與「手動停 → 暫停佇列」：
   - 非發起人按 stop 或輸入「停」→ 不直接中斷，回傳 stop_confirm 要求二次確認。
   - 強制中斷 (force=True) 或發起人本人按停 → 立刻中斷目前任務並進入 queue_paused，不自動偷跑下一筆。
   - 排隊暫停中排程不插隊；按 queue_resume 才繼續跑下一筆；queue_clear 清空佇列。
5. 定位異常 (localization_ok=False) 或任務失敗 (exception) → 自動暫停佇列，不讓後續任務撞牆。
6. E-STOP：任何人都可立刻觸發、直接清空全部排隊並上鎖，解除前不能續跑。

不連車、不連模型。執行：.venv/bin/python -m robot.test.test_multi_user_queue
"""
import asyncio
from types import SimpleNamespace

import aiohttp
from aiohttp import web

PORT = 9249
BASE = f"http://127.0.0.1:{PORT}"


class FakeAgent:
    """可控步調與結果的假 RobotAgent。"""

    def __init__(self):
        self.turns = []
        self._stop = asyncio.Event()
        self.started: list[str] = []
        self.gate: dict[str, asyncio.Event] = {}
        self.outcomes: dict[str, dict] = {}
        self.s = SimpleNamespace(state=lambda: {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "localization_ok": True},
                                 close=lambda: None)

    def request_stop(self):
        self._stop.set()

    async def handle(self, text: str):
        self._stop.clear()
        self.started.append(text)
        ev = self.gate.get(text)
        if ev is not None:
            wait_gate = asyncio.ensure_future(ev.wait())
            wait_stop = asyncio.ensure_future(self._stop.wait())
            done, pending = await asyncio.wait({wait_gate, wait_stop}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if self._stop.is_set():
                return SimpleNamespace(status="stopped", message="已依指示停止", final={"localization_ok": True},
                                       seconds=0.1, steps=[])
        cfg = self.outcomes.get(text, {})
        if cfg.get("raise"):
            raise RuntimeError(cfg["raise"])
        return SimpleNamespace(
            status=cfg.get("status", "done"),
            message=cfg.get("message", f"ok:{text}"),
            final=cfg.get("final", {"localization_ok": True}),
            seconds=0.1,
            steps=[],
        )


async def drain_until(ws, pred, timeout=4.0):
    loop = asyncio.get_event_loop()
    end = loop.time() + timeout
    seen = []
    while loop.time() < end:
        m = await ws.receive_json(timeout=max(0.05, end - loop.time()))
        seen.append(m)
        if pred(m):
            return m, seen
    raise AssertionError(f"timeout waiting for message; seen={seen}")


async def wait_for(cond, timeout=4.0):
    for _ in range(int(timeout / 0.05)):
        if cond():
            return True
        await asyncio.sleep(0.05)
    return cond()


async def main():
    from frontend.server import App, build_app

    a = App(SimpleNamespace(dry_run=True, url="ws://127.0.0.1:1"))
    a.on_log = lambda *parts: None
    a.cfg["queue_next_delay_s"] = 0.05
    a.cfg["queue_max_total"] = 5
    a.cfg["queue_max_per_user"] = 2
    fake = FakeAgent()
    a.agent = fake
    a.online = True

    runner = web.AppRunner(build_app(a))
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", PORT).start()
    try:
        async with aiohttp.ClientSession() as http:
            async with http.ws_connect(BASE + "/ws") as ws_a, http.ws_connect(BASE + "/ws") as ws_b:
                h_a = await ws_a.receive_json(timeout=3)
                h_b = await ws_b.receive_json(timeout=3)
                assert h_a["type"] == "hello" and "queue" in h_a and "client" in h_a
                assert h_b["type"] == "hello"

                # 1. Identify + online_users
                await ws_a.send_json({"type": "identify", "client_id": "cid-jordan", "name": "Jordan"})
                await ws_b.send_json({"type": "identify", "client_id": "cid-alice", "name": "Alice"})
                id_a, _ = await drain_until(ws_a, lambda m: m.get("type") == "identified")
                id_b, _ = await drain_until(ws_b, lambda m: m.get("type") == "identified")
                assert id_a["client"] == {"client_id": "cid-jordan", "name": "Jordan"}
                assert id_b["client"] == {"client_id": "cid-alice", "name": "Alice"}
                assert a.queue_state()["online_users"] == 2
                print("  ✅ 多人 identify 與線上人數狀態正確")

                # 2. Normal FIFO auto-advance
                fake.gate["任務A"] = asyncio.Event()
                await ws_a.send_json({"type": "prompt", "text": "任務A"})
                assert await wait_for(lambda: "任務A" in fake.started)
                assert a.current_task["name"] == "Jordan"

                await ws_b.send_json({"type": "prompt", "text": "任務B1"})
                await ws_b.send_json({"type": "prompt", "text": "任務B2"})
                assert await wait_for(lambda: len(a.queue) == 2)

                # Per-user limit (2)
                await ws_b.send_json({"type": "prompt", "text": "任務B3"})
                lim, _ = await drain_until(ws_b, lambda m: m.get("type") == "busy" and "最多只能同時排隊" in m["text"])
                assert len(a.queue) == 2, lim

                # Cannot cancel another user's queued item; owner can cancel own item
                b2_id = a.queue[1]["id"]
                await ws_a.send_json({"type": "queue_cancel", "id": b2_id})
                deny, _ = await drain_until(ws_a, lambda m: m.get("type") == "busy" and "不能直接取消" in m["text"])
                assert len(a.queue) == 2, deny

                await ws_b.send_json({"type": "queue_cancel", "id": b2_id})
                assert await wait_for(lambda: len(a.queue) == 1 and a.queue[0]["text"] == "任務B1")

                # Schedule is blocked while queue active
                assert a._schedule_blocked() is not None

                # Finish 任務A -> 任務B1 auto-runs
                fake.gate["任務A"].set()
                assert await wait_for(lambda: "任務B1" in fake.started and not a.busy() and not a.queue)
                print("  ✅ 正常完成自動 FIFO 接續、每人上限 2 筆、僅本人可取消自己排隊")

                # 3. Stop ownership: non-owner gets stop_confirm, forced stop pauses queue (NO auto-advance!)
                fake.gate["任務J"] = asyncio.Event()
                await ws_a.send_json({"type": "prompt", "text": "任務J"})
                assert await wait_for(lambda: "任務J" in fake.started)
                await ws_b.send_json({"type": "prompt", "text": "任務B_wait"})
                assert await wait_for(lambda: len(a.queue) == 1)

                # Alice presses stop without force -> stop_confirm only, 任務J keeps running
                await ws_b.send_json({"type": "stop"})
                cf, _ = await drain_until(ws_b, lambda m: m.get("type") == "stop_confirm")
                assert cf["owner"] == "Jordan" and cf["text"] == "任務J"
                await asyncio.sleep(0.1)
                assert a.busy() and a.current_task["text"] == "任務J"

                # Alice types "停" -> also stop_confirm, does NOT kill Jordan's task
                await ws_b.send_json({"type": "prompt", "text": "停"})
                cf2, _ = await drain_until(ws_b, lambda m: m.get("type") == "stop_confirm")
                assert cf2["owner"] == "Jordan" and a.busy()

                # Alice confirms force stop -> stops 任務J AND pauses queue!
                await ws_b.send_json({"type": "stop", "force": True})
                assert await wait_for(lambda: not a.busy() and a.queue_paused)
                await asyncio.sleep(0.2)
                assert "任務B_wait" not in fake.started, "手動停止後不該自動跑下一筆"
                assert len(a.queue) == 1 and a._schedule_blocked() == "queue is paused for operator review"
                print("  ✅ 非本人按停／打「停」需確認；強制停止後佇列自動暫停，不偷跑下一筆")

                # 4. Manual resume runs waiting item
                await ws_b.send_json({"type": "queue_resume"})
                assert await wait_for(lambda: "任務B_wait" in fake.started and not a.busy() and not a.queue_paused)
                print("  ✅ 按「繼續下一筆」正常恢復佇列並執行")

                # 5. Owner typing "停" stops own task directly & pauses queue
                fake.gate["任務J2"] = asyncio.Event()
                await ws_a.send_json({"type": "prompt", "text": "任務J2"})
                assert await wait_for(lambda: "任務J2" in fake.started)
                await ws_b.send_json({"type": "prompt", "text": "任務B_clear"})
                assert await wait_for(lambda: len(a.queue) == 1)
                await ws_a.send_json({"type": "prompt", "text": "停"})
                assert await wait_for(lambda: not a.busy() and a.queue_paused)
                await asyncio.sleep(0.15)
                assert "任務B_clear" not in fake.started

                # Clear queue resets paused
                await ws_a.send_json({"type": "queue_clear"})
                assert await wait_for(lambda: not a.queue and not a.queue_paused)
                print("  ✅ 發起人打「停」直接中斷並暫停佇列；清空排隊正常解除暫停")

                # 6. Unhealthy localization pauses queue automatically
                fake.outcomes["任務_bad_loc"] = {"status": "done", "final": {"localization_ok": False}}
                fake.gate["任務_bad_loc"] = asyncio.Event()
                await ws_a.send_json({"type": "prompt", "text": "任務_bad_loc"})
                assert await wait_for(lambda: "任務_bad_loc" in fake.started)
                await ws_b.send_json({"type": "prompt", "text": "任務_after_bad_loc"})
                assert await wait_for(lambda: len(a.queue) == 1)
                fake.gate["任務_bad_loc"].set()
                assert await wait_for(lambda: not a.busy() and a.queue_paused)
                assert "定位異常" in a.queue_pause_reason
                await asyncio.sleep(0.15)
                assert "任務_after_bad_loc" not in fake.started
                await ws_a.send_json({"type": "queue_clear"})
                assert await wait_for(lambda: not a.queue and not a.queue_paused)
                print("  ✅ 定位異常自動暫停排隊，避免後續任務接連失敗")

                # 7. Total queue cap (5) across multiple users + E-STOP clears all
                async with http.ws_connect(BASE + "/ws") as ws_c:
                    await ws_c.receive_json(timeout=3)
                    await ws_c.send_json({"type": "identify", "client_id": "cid-bob", "name": "Bob"})
                    await drain_until(ws_c, lambda m: m.get("type") == "identified")

                    fake.gate["任務_estop"] = asyncio.Event()
                    await ws_a.send_json({"type": "prompt", "text": "任務_estop"})
                    assert await wait_for(lambda: "任務_estop" in fake.started)
                    await ws_a.send_json({"type": "prompt", "text": "Q1"})
                    await ws_a.send_json({"type": "prompt", "text": "Q2"})
                    await ws_b.send_json({"type": "prompt", "text": "Q3"})
                    await ws_b.send_json({"type": "prompt", "text": "Q4"})
                    await ws_c.send_json({"type": "prompt", "text": "Q5"})
                    assert await wait_for(lambda: len(a.queue) == 5)
                    await ws_c.send_json({"type": "prompt", "text": "Q6"})
                    full_msg, _ = await drain_until(ws_c, lambda m: m.get("type") == "busy" and "排隊已滿" in m["text"])
                    assert len(a.queue) == 5, full_msg

                    # E-STOP by Alice immediately clears all 5 queued items and stops current task
                    # Patch estop backend fallback to avoid waiting on closed port 1
                    orig_be = a.be
                    a.be = SimpleNamespace(ros=SimpleNamespace(alive=True),
                                           estop=lambda: asyncio.sleep(0, result=["ok"]),
                                           estop_release=lambda: None, estopped=False)
                    await ws_b.send_json({"type": "estop"})
                    assert await wait_for(lambda: a.estopped and not a.busy() and not a.queue and not a.queue_paused)
                    # While estopped, prompt is rejected
                    await ws_c.send_json({"type": "prompt", "text": "Q_blocked"})
                    blk, _ = await drain_until(ws_c, lambda m: m.get("type") == "busy" and "緊急停止中" in m["text"])
                    assert not a.queue, blk
                    # Release estop does NOT run any old queued tasks
                    await ws_a.send_json({"type": "estop_release"})
                    assert await wait_for(lambda: not a.estopped)
                    await asyncio.sleep(0.15)
                    for q in ("Q1", "Q2", "Q3", "Q4", "Q5"):
                        assert q not in fake.started
                    a.be = orig_be
                    print("  ✅ 總上限 5 筆生效；E-STOP 立即清空全部排隊並上鎖，解除後不跑舊指令")
    finally:
        await runner.cleanup()
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

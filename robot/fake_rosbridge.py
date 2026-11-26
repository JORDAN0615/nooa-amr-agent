"""假的 rosbridge 伺服器：在本機模擬 Perceptor，讓 Ros2Backend 不用真機就能測。

模擬內容：
  - /visual_slam/status：vo_state=1（或 tracking=False 時 0）
  - /tf：map→odom（固定偏移，模擬 planar_map_odom）+ odom→base_link（模擬輪速計），組起來才是真實位置
  - /goal_pose：收到就建立一個 Nav2 goal，status ACCEPTED → EXECUTING → SUCCEEDED
    x > 15 的目標模擬「路徑被擋」→ ABORTED
  - /navigate_to_pose/_action/cancel_goal：取消執行中的 goal
  - /rosapi/nodes：回傳 node 清單

執行：uv run python -m robot.fake_rosbridge   （ws://localhost:9090）
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import uuid as uuidlib

import websockets


class FakePerceptor:
    def __init__(self, drive_speed: float = 5.0, tracking: bool = True, nodes=None):
        self.x, self.y, self.yaw = 0.0, 0.0, 0.0
        self.speed = drive_speed            # 模擬速度（m/s），測試時開快一點
        self.tracking = tracking
        self.nodes = nodes if nodes is not None else ["/nvblox_node", "/bt_navigator", "/visual_slam_node"]
        self.goals: dict[tuple, int] = {}   # uuid -> status
        self.stamps: dict[tuple, int] = {}  # uuid -> 接受時間（秒，遞增）
        self._clock = 1000
        self.clients: dict = {}             # ws -> set(subscribed topics)
        self.received: list[tuple[str, dict]] = []
        self.map_to_odom = (1.0, 0.5, math.radians(30))   # 故意不是 0：只看 odom 會算錯位置
        self.tf_alive = True
        self.health = {"reason": "ok", "tilt": 0.4, "localized": "True"}   # /planar_map_odom/status
        self.health_alive = True

    async def broadcast(self, topic: str, msg: dict) -> None:
        for ws, topics in list(self.clients.items()):
            if topic in topics:
                try:
                    await ws.send(json.dumps({"op": "publish", "topic": topic, "msg": msg}))
                except websockets.ConnectionClosed:
                    pass

    def odom_to_base(self) -> tuple[float, float, float]:
        """odom→base_link = (map→odom)^-1 ∘ map→base_link。"""
        ox, oy, oyaw = self.map_to_odom
        dx, dy = self.x - ox, self.y - oy
        c, s = math.cos(-oyaw), math.sin(-oyaw)
        return c * dx - s * dy, s * dx + c * dy, math.radians(self.yaw) - oyaw

    async def publish_status(self) -> None:
        await self.broadcast("/navigate_to_pose/_action/status", {"status_list": [
            {"goal_info": {"goal_id": {"uuid": list(k)}, "stamp": {"sec": self.stamps.get(k, 0), "nanosec": 0}},
             "status": s}
            # 跟真的 Nav2 一樣不保證順序：故意把最新的放最前面
            for k, s in reversed(list(self.goals.items()))]})

    async def periodic(self) -> None:
        while True:
            await self.broadcast("/visual_slam/status", {"vo_state": 1 if self.tracking else 0})
            if self.health_alive:
                h = self.health
                await self.broadcast("/planar_map_odom/status", {"data": (
                    f"source=wheel localized={h['localized']} publish_tf=True enforce=True "
                    f"counts={{'published': 1, 'tilt': 7, 'jump': 3}} map_odom=(1.0, 0.5, 0.52) "
                    f"tilt={h['tilt']} reason={h['reason']}")})
            if self.tf_alive:
                await self.broadcast("/tf", {"transforms": [
                    _tf("map", "odom", *self.map_to_odom),
                    _tf("odom", "base_link", *self.odom_to_base())]})
            await asyncio.sleep(0.1)

    async def run_goal(self, key: tuple, msg: dict) -> None:
        p, q = msg["pose"]["position"], msg["pose"]["orientation"]
        self._clock += 1
        self.stamps[key] = self._clock
        self.goals[key] = 1
        await self.publish_status()
        await asyncio.sleep(0.1)
        self.goals[key] = 2
        await self.publish_status()
        if p["x"] > 15:                     # 模擬路被擋住
            await asyncio.sleep(0.3)
            self.goals[key] = 6
            await self.publish_status()
            return
        while self.goals[key] == 2:
            d = math.dist((self.x, self.y), (p["x"], p["y"]))
            if d < 0.05:
                self.yaw = math.degrees(2 * math.atan2(q["z"], q["w"]))
                self.goals[key] = 4
                break
            step = min(d, self.speed * 0.1)
            self.x += (p["x"] - self.x) / d * step
            self.y += (p["y"] - self.y) / d * step
            await asyncio.sleep(0.1)
            await self.publish_status()
        await self.publish_status()

    async def handler(self, ws) -> None:
        self.clients[ws] = set()
        try:
            async for raw in ws:
                m = json.loads(raw)
                op = m["op"]
                if op == "subscribe":
                    self.clients[ws].add(m["topic"])
                elif op == "publish":
                    self.received.append((m["topic"], m["msg"]))
                    if m["topic"] == "/goal_pose":
                        key = tuple(uuidlib.uuid4().bytes)
                        asyncio.create_task(self.run_goal(key, m["msg"]))
                elif op == "call_service":
                    if m["service"] == "/rosapi/nodes":
                        values = {"nodes": self.nodes}
                    elif m["service"] == "/navigate_to_pose/_action/cancel_goal":
                        for k, s in self.goals.items():
                            if s in (1, 2):
                                self.goals[k] = 5
                        await self.publish_status()
                        values = {"return_code": 0}
                    else:
                        await ws.send(json.dumps({"op": "service_response", "id": m["id"],
                                                  "service": m["service"], "result": False,
                                                  "values": "service not found"}))
                        continue
                    await ws.send(json.dumps({"op": "service_response", "id": m["id"],
                                              "service": m["service"], "result": True, "values": values}))
        finally:
            self.clients.pop(ws, None)


def _tf(parent: str, child: str, x: float, y: float, yaw: float) -> dict:
    return {"header": {"frame_id": parent, "stamp": {"sec": 0, "nanosec": 0}}, "child_frame_id": child,
            "transform": {"translation": {"x": x, "y": y, "z": 0.0},
                          "rotation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}}}


async def serve(port: int = 9090, **kw):
    fake = FakePerceptor(**kw)
    server = await websockets.serve(fake.handler, "127.0.0.1", port)
    task = asyncio.create_task(fake.periodic())
    return fake, server, task


async def main():
    _, server, _ = await serve(int(os.environ.get("PORT", 9090)), drive_speed=1.0)
    print("fake rosbridge on ws://127.0.0.1:9090 (Ctrl-C to stop)")
    await server.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())

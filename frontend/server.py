"""NOOA AMR agent 的網頁 UI：跟 agent 對話、看相機、看 YOLO／DINO 的框、看 agent 每一步做了什麼。

    uv run python -m frontend.server                    # http://localhost:8765 （連 perceptor.yaml 的 rosbridge）
    uv run python -m frontend.server --dry-run          # agent 只規劃、不動車
    uv run python -m frontend.server --url ws://127.0.0.1:9090 --port 8080

架構：瀏覽器 ⇄ WebSocket /ws ⇄ 這個程式（同一個 process 裡跑 RobotAgent）⇄ rosbridge ⇄ 車子
  - 相機：訂閱 frontend/config.yaml 的 CompressedImage（前、左、右），縮圖後轉給瀏覽器（每顆最多 camera_fps 張／秒）；
    沒有瀏覽器開著網頁超過 camera_idle_s 秒就取消訂閱
  - YOLO 框：車上 person_follower 發的 /follow_person/boxes（JSON）
  - DINO 框：robot.object_nav.OBSERVERS（look_for / go_to_object 每次偵測都通知：照片、候選框、選中的框）
  - agent 過程：RobotAgent.on_event（每一步選的 tool、參數、理由、結果）＋ log 文字
  - 小地圖：/map、車子位置（TF）、Nav2 的 /plan（只在有導航目標在跑時），有瀏覽器開著才訂閱（robot/minimap.py）
同時只跑一句話；執行中可以按「停」（跟終端機說「停」一樣）。

車子沒連上（車子關機、重開後 rosbridge 還沒起來）時 agent 用離線模式（robot/offline_backend.py）：可以查記憶、
管排程、回答問題，要用到車的 tool 一律拒絕、不送任何東西；排程到點照樣跳過。連上後自動換成真的連線，
換的時候一定等正在跑的那句話做完（一句話跑到一半不換 agent），前面的對話保留。
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import ipaddress
import json
import os
import re
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
import yaml
from aiohttp import WSMsgType, web

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")

from robot import object_nav                                       # noqa: E402
from robot.agent import LlmPlanner, OperatorAction, RobotAgent, is_stop   # noqa: E402
from robot.backend import RobotError                                  # noqa: E402
from robot.localization import LocalizationService, RelocalizationPolicy   # noqa: E402
from robot.minimap import MinimapFeed, map_goal                       # noqa: E402
from robot.scheduler import ScheduleRunner, ScheduleStore                # noqa: E402
from robot.skills import RobotSkills                                  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATIC = HERE / "static"


DEFAULT_QUEUE_MAX_TOTAL = 5
DEFAULT_QUEUE_MAX_PER_USER = 2
DEFAULT_QUEUE_NEXT_DELAY_S = 0.5


def _sanitize_client_id(raw) -> str:
    if not isinstance(raw, str):
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", raw.strip())
    return cleaned[:32]


def _sanitize_name(raw, fallback: str) -> str:
    if not isinstance(raw, str):
        return fallback
    cleaned = " ".join(raw.strip().split())
    return cleaned[:20] if cleaned else fallback


class Hub:
    """所有連上的瀏覽器；broadcast 一次送給全部。"""

    def __init__(self):
        self.clients: set[web.WebSocketResponse] = set()

    async def send(self, ws, msg: dict) -> None:
        try:
            await ws.send_str(json.dumps(msg, ensure_ascii=False, default=str))
        except Exception:
            self.clients.discard(ws)

    def broadcast(self, msg: dict) -> None:
        for ws in list(self.clients):
            asyncio.ensure_future(self.send(ws, msg))


class App:
    def __init__(self, args):
        self.args = args
        self.cfg = yaml.safe_load((HERE / "config.yaml").read_text())
        self.hub = Hub()
        self.be = self.llm = self.agent = None
        self.online = False            # agent 現在用的是連上車子的連線（False：離線模式或還在啟動）
        self._ready = None             # 連上了、還沒換上的 (連線, svc, policy)：等沒有指令在跑時換
        self._perc_check = 0.0
        self.estopped = False          # 緊急停止鎖住（重連後也要保持）
        self.turn: asyncio.Task | None = None
        self.turn_label = ""                         # 正在跑的是誰的指令（操作員／排程「巡檢」）
        self._clients_info: dict[web.WebSocketResponse, dict] = {}
        self.queue: list[dict] = []                  # 多人排隊佇列（FIFO）
        self.current_task: dict | None = None        # 目前執行中任務的發起者與內容
        self.queue_paused = False                    # 手動按停或異常時暫停佇列，不自動續跑
        self.queue_pause_reason = ""
        self._manual_stop_by: str | None = None
        self._next_queue_id = 1
        self._drain_task: asyncio.Task | None = None
        self.frames: dict[str, dict] = {}            # 相機 id → 最新一張（JPEG bytes、時間）
        self.sent_at: dict[str, float] = {}
        self._mjpeg_frames: dict[str, tuple[int, bytes, float, int, int]] = {}  # cam → (seq, jpg, t, src_w, src_h)
        self._mjpeg_events: dict[str, asyncio.Event] = {}
        self._cam_fps_times: dict[str, list[float]] = {}
        self._stream_clients = 0                     # 連著 /stream/{cam} 的瀏覽器影像連線數
        self._stopping = False
        self._ws_no_video: set[web.WebSocketResponse] = set()  # 改走 HTTP MJPEG 的 /ws 連線（不推 base64 frame）
        self.cam_watched_at = float("-inf")          # 最後一次有瀏覽器開著網頁（monotonic）；沒人看就不收相機
        self.history: list[dict] = []                # 新開的瀏覽器補看最近的事件
        self.yolo_last: dict | None = None
        self._yolo_watchers: set = set()             # 勾選「一直顯示 YOLO 框」的瀏覽器連線（自動喚醒車上 lazy YOLO）
        self._last_yolo_wake = 0.0
        self.minimap: MinimapFeed | None = None      # 掛在目前 agent 的連線（self.be.ros）上；換連線就重建

    # ── 事件 ──
    def push(self, msg: dict, keep: bool = True) -> None:
        if keep:
            self.history = (self.history + [msg])[-300:]
        self.hub.broadcast(msg)

    def on_agent_event(self, ev: dict) -> None:
        if ev.get("images"):
            ev["images"] = [self.file_url(p) for p in ev["images"]]
        self.push({**ev, "kind": ev.get("type"), "type": "agent"})

    def on_log(self, *parts) -> None:
        text = " ".join(str(p) for p in parts)
        print(text, flush=True)
        self.push({"type": "log", "t": time.time(), "text": text})

    def on_dino(self, ev: dict) -> None:
        ev = {**ev, "image": self.file_url(ev.get("image"))}
        self.push({"type": "dino", "t": time.time(), **ev})

    def file_url(self, p) -> str | None:
        if not p:
            return None
        p = Path(p)
        if not p.is_absolute():
            p = (ROOT / p).resolve()
        try:
            rel = p.relative_to(ROOT / "runs")
        except ValueError:
            return None
        return f"/runs/{rel.as_posix()}"

    # ── 相機與 YOLO ──
    def on_camera(self, cam_id: str, msg: dict) -> None:
        self.frames[cam_id] = {"data": msg.get("data"), "t": time.time()}

    async def camera_loop(self) -> None:
        """每顆相機最多 camera_fps 張／秒：縮圖後推送給 /stream/{cam}（原生 MJPEG）；
        只有沒走 MJPEG 的舊 /ws 連線才轉 base64 推到 WebSocket，避免把文字／輸入主執行緒塞爆。"""
        from PIL import Image as PILImage
        period = 1.0 / max(1, self.cfg.get("camera_fps", 6))
        maxw, q = self.cfg.get("camera_max_width", 960), self.cfg.get("camera_jpeg_quality", 70)
        while True:
            await asyncio.sleep(period / 2)
            if not self.hub.clients and self._stream_clients <= 0:
                continue
            for cam_id, f in list(self.frames.items()):
                if f.get("sent") or not f.get("data"):
                    continue
                f["sent"] = True
                try:
                    raw = base64.b64decode(f["data"]) if isinstance(f["data"], str) else bytes(f["data"])
                    out = await asyncio.to_thread(_shrink, raw, maxw, q, PILImage)
                except Exception as e:
                    self.on_log(f"[ui] 相機 {cam_id} 影像轉換失敗：{e!r}")
                    continue
                prev = self._mjpeg_frames.get(cam_id)
                seq = (prev[0] + 1) if prev else 1
                self._mjpeg_frames[cam_id] = (seq, out[0], f["t"], out[3], out[4])
                now_m = time.monotonic()
                ts_list = self._cam_fps_times.setdefault(cam_id, [])
                ts_list.append(now_m)
                self._cam_fps_times[cam_id] = [t for t in ts_list if now_m - t < 2.0]
                ev = self._mjpeg_events.pop(cam_id, None)
                if ev is not None:
                    ev.set()
                ws_video_clients = [ws for ws in self.hub.clients if ws not in self._ws_no_video]
                if ws_video_clients:
                    msg = {"type": "frame", "cam": cam_id, "t": f["t"], "w": out[1], "h": out[2],
                           "src_w": out[3], "src_h": out[4],
                           "jpeg": base64.b64encode(out[0]).decode()}
                    if not self._ws_no_video:
                        self.push(msg, keep=False)
                    else:
                        for ws in ws_video_clients:
                            asyncio.ensure_future(self.hub.send(ws, msg))

    def _cam_meta(self) -> dict[str, dict]:
        now_m = time.monotonic()
        meta: dict[str, dict] = {}
        for cam_id, (_seq, _jpg, ts, sw, sh) in list(self._mjpeg_frames.items()):
            times = [t for t in self._cam_fps_times.get(cam_id, []) if now_m - t < 2.0]
            self._cam_fps_times[cam_id] = times
            meta[cam_id] = {"t": round(ts, 2), "src_w": sw, "src_h": sh, "fps": round(len(times) / 2.0, 1)}
        return meta

    async def handle_stream(self, request: web.Request) -> web.StreamResponse:
        """原生 HTTP MJPEG 串流（/stream/{cam}）：瀏覽器背景解碼，不經 WebSocket base64 JSON。"""
        cam_id = request.match_info["cam"]
        enabled = {c["id"] for c in self.cfg["cameras"] if c.get("enabled")}
        if cam_id not in enabled:
            raise web.HTTPNotFound()
        resp = web.StreamResponse(headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        })
        await resp.prepare(request)
        self._stream_clients += 1
        self.cam_watched_at = time.monotonic()
        last_seq = 0
        try:
            while not self._stopping:
                cur = self._mjpeg_frames.get(cam_id)
                if cur is not None and cur[0] != last_seq:
                    seq, jpg = cur[0], cur[1]
                    last_seq = seq
                    header = (
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode()
                    )
                    await resp.write(header + jpg + b"\r\n")
                    continue
                ev = self._mjpeg_events.get(cam_id)
                if ev is None:
                    ev = asyncio.Event()
                    self._mjpeg_events[cam_id] = ev
                try:
                    await asyncio.wait_for(ev.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    if request.transport is None or request.transport.is_closing():
                        break
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError, Exception):
            pass
        finally:
            self._stream_clients = max(0, self._stream_clients - 1)
        return resp

    def on_yolo(self, msg: dict) -> None:
        try:
            d = json.loads(msg["data"])
        except Exception:
            return
        self.yolo_last = d
        self.push({"type": "yolo", "t": time.time(), **d}, keep=False)

    def busy(self) -> bool:
        return self.turn is not None and not self.turn.done()

    # ── 多人身分與排隊佇列 ──
    def _client_info(self, ws) -> dict:
        info = self._clients_info.get(ws)
        if info is None:
            cid = uuid.uuid4().hex[:8]
            info = {"client_id": cid, "name": f"操作員-{cid[:4].upper()}"}
            self._clients_info[ws] = info
        return info

    def queue_state(self) -> dict:
        return {
            "type": "queue",
            "current": dict(self.current_task) if self.current_task else None,
            "items": [dict(x) for x in self.queue],
            "paused": self.queue_paused,
            "pause_reason": self.queue_pause_reason,
            "online_users": len(self.hub.clients),
        }

    def broadcast_queue(self) -> None:
        self.hub.broadcast(self.queue_state())

    def _cancel_drain(self) -> None:
        if self._drain_task is not None and not self._drain_task.done():
            self._drain_task.cancel()
        self._drain_task = None

    def _clear_queue(self) -> int:
        self._cancel_drain()
        n = len(self.queue)
        self.queue.clear()
        self.queue_paused = False
        self.queue_pause_reason = ""
        return n

    def _request_stop(self, by_name: str, forced: bool = False) -> None:
        if not self.busy() or self.agent is None:
            return
        self._manual_stop_by = by_name
        self.agent.request_stop()
        cur = self.current_task or {}
        who = cur.get("name") or "目前任務"
        msg = (f"[ui] {by_name} 強制中斷了 {who} 的任務，正在停止…"
               if forced else f"[ui] 收到 {by_name} 的「停」，正在停止…")
        self.push({"type": "log", "t": time.time(), "text": msg})
        if forced:
            self.push({"type": "sys", "t": time.time(), "text": f"{by_name} 已強制中斷 {who} 的任務"})

    def _start_user_turn(self, text: str, client_id: str | None = None, name: str = "操作員",
                         action=None) -> None:
        self._cancel_drain()
        self._manual_stop_by = None
        self.turn_label = f"{name} 的指令"
        self.current_task = {
            "text": text,
            "client_id": client_id,
            "name": name,
            "source": None,
            "t": time.time(),
        }
        self.broadcast_queue()
        self.turn = asyncio.ensure_future(self.run_turn(text, sender=name, client_id=client_id, action=action))

    def _schedule_drain(self) -> None:
        self._cancel_drain()
        delay = float(self.cfg.get("queue_next_delay_s", DEFAULT_QUEUE_NEXT_DELAY_S))
        self._drain_task = asyncio.ensure_future(self._drain_after(delay))

    async def _drain_after(self, delay: float) -> None:
        try:
            if self.turn is not None and not self.turn.done():
                await asyncio.gather(self.turn, return_exceptions=True)
            if delay > 0:
                await asyncio.sleep(delay)
            self._start_next_from_queue()
        except asyncio.CancelledError:
            pass

    def _start_next_from_queue(self) -> bool:
        if self.busy() or self.estopped or self.queue_paused or self.agent is None or not self.queue:
            return False
        nxt = self.queue.pop(0)
        self._start_user_turn(nxt["text"], client_id=nxt["client_id"], name=nxt["name"])
        return True

    async def _wake_yolo_once(self) -> None:
        if self.be is None or not hasattr(self.be, "_wake_follower") or not self.be.ros.alive:
            return
        self._last_yolo_wake = time.monotonic()
        await self.be._wake_follower(ttl_s=18.0)

    async def robot_loop(self) -> None:
        next_try = 0.0
        while True:
            await asyncio.sleep(1.0)
            self.robot_tick()
            if self._yolo_watchers and time.monotonic() - self._last_yolo_wake >= 8.0:
                await self._wake_yolo_once()
            if self._ready is None and (self.be is None or not self.be.ros.alive) and time.monotonic() >= next_try:
                if not await self.try_connect():                 # 沒連上或連線斷了：重連；連不上就用離線模式
                    next_try = time.monotonic() + 3.0
            elif (self.online and self._ready is None and not self.be.cuvslam and not self.busy()
                    and time.monotonic() - self._perc_check > 10):
                self._perc_check = time.monotonic()       # 連上時 Perceptor 沒開：每 10 s 看一次，開了就重連（啟用導航／定位）
                if self.be.ros.latest(self.be.t["vslam_status"], max_age_s=2.0) is not None or \
                        await self._vslam_up():
                    self.on_log("[ui] Perceptor 開了，重新連線啟用導航／定位…")
                    try:
                        await self.connect_agent()
                    except Exception as e:
                        self.on_log(f"[ui] 重新連線失敗（{e!r}），稍後再試")
            if not self.agent or not self.hub.clients:
                continue
            try:
                st = self.agent.s.state()
            except Exception as e:
                st = {"error": repr(e)}
            self.push({"type": "robot", "t": time.time(), "busy": self.busy(), "online": self.online,
                       "dry_run": self.args.dry_run, "estop": self.estopped,
                       "cam_meta": self._cam_meta(), **st}, keep=False)

    def robot_tick(self) -> None:
        """連上了就等沒有指令在跑時換上；連線斷了、又沒在跑指令，就先換成離線模式。"""
        if self._ready is not None and not self.busy():
            self._apply_ready()
        if self.online and self._ready is None and not self.be.ros.alive and not self.busy():
            self.go_offline("agent 的 rosbridge 連線斷了")

    async def try_connect(self) -> bool:
        """試著連上車子。連不上：還沒有 agent 就先用離線模式（之後每次失敗不再印，免得洗版）。"""
        try:
            await self.connect_agent()
            return True
        except Exception as e:
            if self.agent is None or (self.online and not self.busy()):
                self.go_offline(f"連不上車子（{e!r}）")
            return False

    async def estop(self, by_name: str | None = None) -> None:
        """E-STOP：先鎖住、清空排隊佇列、中斷 agent，再叫車停（零速度、跟隨停、取消所有 Nav2 目標）。
        agent 的連線卡住時另開一條新連線送。"""
        self.estopped = True
        dropped = self._clear_queue()
        who = f"（由 {by_name} 觸發）" if by_name else ""
        self.push({"type": "estop", "t": time.time(), "on": True, "text": f"緊急停止{who}：送出停車指令…"})
        if dropped:
            self.push({"type": "sys", "t": time.time(), "text": f"因緊急停止，已清空排隊中的 {dropped} 筆任務"})
        self.broadcast_queue()
        if self.agent is not None and self.turn is not None and not self.turn.done():
            self.agent.request_stop()
        out = None
        if self.be is not None and self.be.ros.alive:
            try:
                out = await asyncio.wait_for(self.be.estop(), 4.0)
            except Exception as e:
                self.on_log(f"[ui] E-STOP 經 agent 連線失敗（{e!r}），改用新連線")
        if out is None:
            from robot.ros2_backend import Ros2Backend
            be = Ros2Backend(url=self.args.url)
            try:
                await asyncio.wait_for(be.__aenter__(), 4.0)
                out = await asyncio.wait_for(be.estop(), 4.0)
            except Exception as e:
                out = [f"FAILED: {e!r}"]
            finally:
                try:
                    await be.__aexit__(None, None, None)
                except Exception:
                    pass
        if self.be is not None and self.estopped:       # 送的途中（最多十幾秒）有人按了解除：不要再鎖回去
            self.be.estopped = True
        if self.turn is not None and not self.turn.done():
            try:
                await asyncio.wait_for(asyncio.shield(self.turn), 5.0)
            except Exception:
                self.turn.cancel()
        failed = [o for o in out if o.startswith("FAILED")]
        self.on_log("[ui] E-STOP：" + "；".join(out))
        text = ("已送出：零速度、停止跟隨、取消所有導航目標" if not failed else
                f"有 {len(failed)} 項沒送成功（詳見 log）。請用遙控器或車上的急停按鈕確認車子停了")
        if not self.estopped:
            text += "（送的途中已解除急停）"
        self.push({"type": "estop", "t": time.time(), "on": self.estopped, "text": text})

    def estop_release(self, by_name: str | None = None) -> None:
        self.estopped = False
        if self.be is not None:
            self.be.estop_release()
        who = f"（由 {by_name} 操作）" if by_name else ""
        self.on_log(f"[ui] E-STOP 解除{who}")
        self.push({"type": "estop", "t": time.time(), "on": False, "text": f"緊急停止已解除{who}"})
        self.broadcast_queue()

    async def _vslam_up(self) -> bool:
        try:
            await self.be.ros.wait_message(self.be.t["vslam_status"], timeout=1.0)
            return True
        except Exception:
            return False

    # ── 啟動 ──
    async def start(self, _app=None) -> None:
        from nooa.unifiedllm import get_llm_client
        self.llm = get_llm_client("deepseek")
        object_nav.OBSERVERS.append(self.on_dino)
        asyncio.ensure_future(self.camera_loop())
        asyncio.ensure_future(self.cam_link_loop())
        asyncio.ensure_future(self.schedule_loop())
        asyncio.ensure_future(self.minimap_loop())
        await self.try_connect()                                   # 車子還沒好：先用離線模式，robot_loop 會一直重試
        asyncio.ensure_future(self.robot_loop())

    def _make_agent(self, be, svc=None, policy=None) -> RobotAgent:
        skills = RobotSkills(be, self.llm, svc, policy, dry_run=self.args.dry_run, log=self.on_log)
        agent = RobotAgent(skills, LlmPlanner(self.llm), be.cfg.get("operator"), log=self.on_log)
        agent.turns = self.agent.turns if self.agent else []      # 換連線後記得前面說過的話
        agent.on_event = self.on_agent_event
        return agent

    def _set_agent(self, agent: RobotAgent) -> None:
        """換 agent（離線 ↔ 連上）。舊 agent 的記憶庫、排程庫連線等背景的巡檢描述做完再關（以前一直開著）。"""
        old, self.agent = self.agent, agent
        if old is not None:
            asyncio.ensure_future(_retire(old))

    def go_offline(self, why: str) -> None:
        """agent 換成離線模式（只在沒有指令在跑時呼叫）。斷掉的連線關掉；robot_loop 看到沒有連線會一直重連。"""
        from robot.offline_backend import OfflineBackend
        self._set_agent(self._make_agent(OfflineBackend()))
        self.online = False
        old_be, self.be = self.be, None
        if old_be is not None:
            asyncio.ensure_future(_close(old_be))
        self.on_log(f"[ui] {why}：agent 先用離線模式（可以查記憶、管排程、回答問題；要用到車子的指令會拒絕），"
                    "連上後自動切換")

    async def connect_agent(self) -> None:
        """agent 用的連線（控制車子、TF、狀態）。斷線時 robot_loop 會再呼叫一次。
        連上後先放在 _ready，沒有指令在跑時才換上（_apply_ready）：一句話跑到一半不換 agent。"""
        from robot.ros2_backend import Ros2Backend
        be = Ros2Backend(url=self.args.url)
        try:
            await be.__aenter__()
        except BaseException:
            await _close(be)
            raise
        await asyncio.sleep(0.3)
        perception = True
        try:                    # Perceptor 沒開（例如停掉在錄 bag）時照樣連上：看、找人、問答都能用，只有導航和定位會拒絕
            await be.start_cuvslam()
            await be.start_nvblox()
        except RobotError as e:
            perception = False
            self.on_log(f"[ui] 感知沒在跑，導航／定位先不能用，其他能力照常：{e}")
        svc = policy = None
        rc = be.cfg.get("relocalization", {})
        if perception and rc.get("enabled") and not self.args.dry_run:
            svc = LocalizationService(be)
            await svc.start()
            policy = RelocalizationPolicy(rc)
        if self._ready is not None:                                 # 之前連上但還沒換上的：用新的
            asyncio.ensure_future(_close(self._ready[0]))
        self._ready = (be, svc, policy)
        if self.busy():
            self.on_log("[ui] 連上 rosbridge；等這句話做完再換上")
        else:
            self._apply_ready()

    def _apply_ready(self) -> None:
        """把 connect_agent 準備好的連線換上（只在沒有指令在跑時呼叫）。"""
        be, svc, policy = self._ready
        self._ready = None
        if not be.ros.alive:                                         # 等的時候又斷了：robot_loop 會再連
            asyncio.ensure_future(_close(be))
            return
        old, self.be = self.be, be
        be.estopped = self.estopped                                  # 等的時候可能按了 E-STOP
        self._set_agent(self._make_agent(be, svc, policy))
        self.online = True
        if old is not None and old is not be:
            asyncio.ensure_future(_close(old))
        self.on_log(f"[ui] 連上 rosbridge，agent 就緒（dry-run={self.args.dry_run}）")

    def _video_base_url(self, ros_url: str) -> str | None:
        base = self.cfg.get("video_base_url")
        if base:
            return str(base).rstrip("/")
        port = int(self.cfg.get("video_http_port") or 0)
        if port <= 0:
            return None
        host = urlsplit(ros_url).hostname
        return f"http://{host}:{port}" if host else None

    async def _probe_video_http(self, base_url: str) -> bool:
        try:
            timeout = aiohttp.ClientTimeout(total=1.5)
            async with aiohttp.ClientSession(timeout=timeout) as sess:
                async with sess.get(f"{base_url}/health") as resp:
                    return resp.status == 200
        except Exception:
            return False

    async def _http_cam_stream(self, cam_id: str, stream_url: str) -> None:
        """從車上 ui_video_node 的 HTTP MJPEG 串流收圖（drop-oldest、不經 rosbridge）。斷線自動重連。"""
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=3.0, sock_read=10.0)
        while True:
            try:
                async with aiohttp.ClientSession(timeout=timeout) as sess:
                    async with sess.get(stream_url) as resp:
                        if resp.status != 200:
                            await asyncio.sleep(2.0)
                            continue
                        reader = resp.content
                        while True:
                            clen = None
                            while True:
                                line = await reader.readline()
                                if not line:
                                    raise EOFError("stream closed")
                                s = line.strip()
                                if not s:
                                    if clen is not None:
                                        break
                                    continue
                                if s.lower().startswith(b"content-length:"):
                                    try:
                                        clen = int(s.split(b":", 1)[1].strip())
                                    except ValueError:
                                        clen = None
                            if clen is None or clen <= 0 or clen > 4 * 1024 * 1024:
                                raise ValueError(f"bad frame length {clen}")
                            jpg = await reader.readexactly(clen)
                            self.frames[cam_id] = {"data": jpg, "t": time.time()}
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(2.0)

    async def cam_link_loop(self) -> None:
        """相機和 YOLO 框連線：
        - 2026-12-09 起相機優先直連車上 ui_video_node 的 HTTP MJPEG（:8096，drop-oldest），完全不經 rosbridge，
          避免 Wi-Fi 慢時把 rosbridge 塞爆、也省下車上 CPU；若車上未開 HTTP 端點則退回走獨立 rosbridge 連線。
        - YOLO 框仍經這條獨立 rosbridge 連線訂閱（資料量極小）。斷線就重連。"""
        from robot.ros2_backend import RosbridgeClient
        url = self.args.url or yaml.safe_load((ROOT / "robot" / "perceptor.yaml").read_text())["rosbridge_url"]
        thr = int(1000 / max(1, self.cfg.get("camera_fps", 3)))
        idle_s = float(self.cfg.get("camera_idle_s", 30))
        cams = [c for c in self.cfg["cameras"] if c.get("enabled")]
        video_base = self._video_base_url(url)
        while True:
            ros = RosbridgeClient(url)
            http_tasks: dict[str, asyncio.Task] = {}
            try:
                await ros.connect()
                ros.on_message(self.cfg["yolo_topic"], self.on_yolo)
                await ros.subscribe(self.cfg["yolo_topic"], "std_msgs/msg/String", throttle_ms=150)
                use_http = bool(video_base and await self._probe_video_http(video_base))
                self.on_log(
                    f"[ui] 相機連線就緒（{'HTTP MJPEG ' + video_base if use_http else 'rosbridge 備援'}）"
                )
                cbs = {}                                       # rosbridge 模式：相機 id → callback；空的 = 沒在收
                while ros.alive:
                    # 沒有瀏覽器開著網頁超過 idle_s 秒就不收相機：車上 ui_video_node 跟著取消 ZED 的壓縮影像（2026-12-08）
                    if self.hub.clients or self._stream_clients > 0:
                        self.cam_watched_at = time.monotonic()
                    want = time.monotonic() - self.cam_watched_at < idle_s
                    if use_http:
                        if want and not http_tasks:
                            for cam in cams:
                                http_tasks[cam["id"]] = asyncio.ensure_future(
                                    self._http_cam_stream(cam["id"], f"{video_base}/stream/{cam['id']}")
                                )
                        elif not want and http_tasks:
                            for t in http_tasks.values():
                                t.cancel()
                            await asyncio.gather(*http_tasks.values(), return_exceptions=True)
                            http_tasks.clear()
                            self.on_log(f"[ui] 網頁關掉 {idle_s:.0f} 秒了，先不收相機畫面（車上不用壓縮影像）")
                    else:
                        if want and not cbs:
                            for cam in cams:
                                cbs[cam["id"]] = lambda m, c=cam["id"]: self.on_camera(c, m)
                                ros.on_message(cam["topic"], cbs[cam["id"]])
                                await ros.subscribe(cam["topic"], "sensor_msgs/msg/CompressedImage", throttle_ms=thr)
                        elif not want and cbs:
                            for cam in cams:
                                ros.off_message(cam["topic"], cbs.pop(cam["id"]))
                                await ros.unsubscribe(cam["topic"])
                            self.on_log(f"[ui] 網頁關掉 {idle_s:.0f} 秒了，先不收相機畫面（車上不用壓縮影像）")
                    await asyncio.sleep(1.0)
                self.on_log("[ui] 相機連線斷了，重新連線…")
            except asyncio.CancelledError:
                for t in http_tasks.values():
                    t.cancel()
                if http_tasks:
                    await asyncio.gather(*http_tasks.values(), return_exceptions=True)
                raise
            except Exception as e:
                self.on_log(f"[ui] 相機連線失敗（{e!r}），3 秒後重試")
            finally:
                for t in http_tasks.values():
                    t.cancel()
                if http_tasks:
                    await asyncio.gather(*http_tasks.values(), return_exceptions=True)
            try:
                await ros.close()
            except Exception:
                pass
            await asyncio.sleep(3.0)

    # ── 小地圖 ──
    async def minimap_loop(self) -> None:
        """有瀏覽器開著、車子連上時，每秒 rate_hz 次推「位置＋路線」；地圖本身走 /minimap/map.png（換圖才重新下載）。"""
        mcfg = self.cfg.get("minimap") or {}
        if not mcfg.get("enabled", True):
            return
        period = 1.0 / max(1.0, float(mcfg.get("rate_hz", 5)))
        while True:
            await asyncio.sleep(period)
            try:
                await self.minimap_tick(mcfg)
            except Exception as e:                                # 小地圖壞掉不能影響其他功能
                self.on_log(f"[ui] 小地圖更新失敗：{e!r}")
                await asyncio.sleep(3.0)

    async def minimap_tick(self, mcfg: dict) -> None:
        be = self.be if self.online else None
        ros = be.ros if be is not None and be.ros.alive else None
        feed = self.minimap
        if feed is not None and feed.ros is not ros:              # 換了連線（重連、離線）：舊的丟掉，新的連線重新訂閱
            self.minimap = feed = None
        if be is None or ros is None:
            return
        if not self.hub.clients:
            if feed is not None:
                await feed.detach()
            return
        if feed is None:
            self.minimap = feed = MinimapFeed(ros, be.t["nav_status"], mcfg.get("map_topic", "/map"),
                                              mcfg.get("plan_topic", "/plan"), int(mcfg.get("max_path_points", 150)))
        await feed.attach()
        self.push(feed.snapshot(be._pose()), keep=False)

    async def handle_minimap_png(self, _request: web.Request) -> web.Response:
        feed = self.minimap
        png = await asyncio.to_thread(feed.png) if feed is not None else None
        if png is None:
            raise web.HTTPNotFound()
        return web.Response(body=png, content_type="image/png")

    async def stop(self, _app=None) -> None:
        self._stopping = True
        for ev in list(self._mjpeg_events.values()):
            ev.set()
        self._mjpeg_events.clear()
        self._cancel_drain()
        if self.turn and not self.turn.done():
            self.agent.request_stop()
            await asyncio.sleep(1.0)
        if self._ready is not None:
            await _close(self._ready[0])
        if self.be:
            await _close(self.be)
        if self.llm:
            await self.llm.aclose()

    # ── 排程 ──
    async def schedule_loop(self) -> None:
        """每 tick_s 秒看有沒有排程到點（robot/scheduler.py）。UI server 關著的時間錯過的不補跑。"""
        cfg = yaml.safe_load((ROOT / "robot" / "perceptor.yaml").read_text()).get("schedule") or {}
        runner = ScheduleRunner(ScheduleStore.from_cfg(cfg), self._schedule_blocked, self._schedule_start,
                                log=self.on_log)
        last = time.time()
        while True:
            await asyncio.sleep(float(cfg.get("tick_s", 20)))
            now = time.time()
            try:
                runner.tick(last, now)
            except Exception as e:
                self.on_log(f"[schedule] 檢查排程失敗：{e!r}")
            last = now

    def _schedule_blocked(self) -> str | None:
        if self.agent is None or not self.online:                  # 離線模式照樣跳過（排程多半要用車）
            return "not connected to the robot"
        if self.estopped:
            return "E-STOP is on"
        if self.turn is not None and not self.turn.done():
            return f"busy with {self.turn_label or 'another request'}"
        if self.queue_paused:
            return "queue is paused for operator review"
        if self.queue:
            return f"busy with {len(self.queue)} queued operator request(s)"
        return None

    def _schedule_start(self, job):
        self._cancel_drain()
        self._manual_stop_by = None
        self.turn_label = f"排程「{job.name}」"
        self.current_task = {
            "text": job.prompt,
            "client_id": None,
            "name": f"排程：{job.name}",
            "source": job.name,
            "t": time.time(),
        }
        self.broadcast_queue()
        self.turn = asyncio.ensure_future(self._scheduled_turn(job))
        return self.turn

    async def _scheduled_turn(self, job, retry_s: float = 10.0) -> tuple[str, str]:
        """排程的那句話。規劃模型第一步就沒做出決定（DeepSeek 偶爾 60 s 逾時；2026-12-03 端到端測試遇到）、
        什麼都還沒做時，等 retry_s 秒再試一次；已經做了任何一步、或有人按停／E-STOP，就不重試。"""
        status, message, steps = await self.run_turn(job.prompt, source=job.name)
        if status == "stopped" and steps == 0 and not self.estopped and not self.agent._stop.is_set():
            self.on_log(f"[schedule] {job.name}：模型沒做出決定（{message[:80]}），{retry_s:.0f} 秒後再試一次")
            await asyncio.sleep(retry_s)
            if not self.estopped and not self.agent._stop.is_set():
                status, message, steps = await self.run_turn(job.prompt, source=job.name)
                message = f"(retried once) {message}"
        return status, message

    # ── 對話 ──
    async def run_turn(self, text: str, source: str | None = None,
                       sender: str | None = None, client_id: str | None = None,
                       action=None) -> tuple[str, str, int]:
        """跑一句話（操作員打的，或排程 source 觸發的）。回傳 (status, message, 做了幾步) 給排程記錄。
        action：不問模型、直接跑這個 tool（網頁地圖點選目標）。"""
        self.push({"type": "user", "t": time.time(), "text": text, "source": source,
                   "sender": sender, "client_id": client_id})
        status = "failed"
        final: dict | None = None
        try:
            r = await (self.agent.run_tool(text, action) if action is not None else self.agent.handle(text))
            status = r.status
            final = r.final if isinstance(r.final, dict) else None
            self.push({"type": "result", "t": time.time(), "status": r.status, "message": r.message,
                       "final": r.final, "seconds": r.seconds, "steps": len(r.steps), "sender": sender})
            return r.status, r.message, len([s for s in r.steps if s.skill not in ("finish", "ask_operator")])
        except Exception as e:
            self.on_log(f"[ui] 這句話執行失敗：{e!r}")
            hint = ("；跟車子的連線斷了，正在自動重連，請稍後再試一次"
                    if self.online and self.be is not None and not self.be.ros.alive else "")
            self.push({"type": "result", "t": time.time(), "status": "stopped", "message": f"執行失敗：{e!r}{hint}",
                       "sender": sender})
            return "failed", repr(e), 0
        finally:
            manual_stop_by = self._manual_stop_by
            self._manual_stop_by = None
            self.current_task = None
            if self.queue and not self.estopped:
                pause_reason = None
                if manual_stop_by:
                    pause_reason = f"已由 {manual_stop_by} 手動停止，請確認後再繼續排隊"
                elif status == "stopped":
                    pause_reason = "上一筆任務已中止，請確認後再繼續排隊"
                elif status == "failed":
                    pause_reason = "上一筆任務執行失敗，請確認後再繼續排隊"
                elif status == "asked":
                    who = sender or "操作員"
                    pause_reason = f"Agent 正在等待 {who} 回覆，已暫停後續排隊"
                elif final and final.get("localization_ok") is False:
                    pause_reason = "定位異常，已暫停後續排隊"
                if pause_reason:
                    self.queue_paused = True
                    self.queue_pause_reason = pause_reason
                    self.push({"type": "sys", "t": time.time(),
                               "text": f"排隊已暫停（剩餘 {len(self.queue)} 筆）：{pause_reason}"})
                elif status == "done" and not self.queue_paused:
                    self._schedule_drain()
            self.broadcast_queue()

    async def handle_ws(self, request: web.Request) -> web.StreamResponse:
        origin = request.headers.get("Origin")
        if origin is not None and urlsplit(origin).netloc.lower() != request.host.lower():
            # 別的網站的頁面（瀏覽器對 WebSocket 不擋跨網站）：以前 Mac 上任何一個網頁都能連進來下指令開車（2026-12-07）
            self.on_log(f"[ui] 拒絕別的網站的頁面連 /ws（Origin {origin}，網址 {request.host}）")
            return web.Response(status=403, text="only the NOOA console page itself may connect")
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=8 * 1024 * 1024)
        await ws.prepare(request)
        if request.query.get("video") == "mjpeg":
            self._ws_no_video.add(ws)
        self.hub.clients.add(ws)
        info = self._client_info(ws)
        try:
            await self.hub.send(ws, {"type": "hello", "config": {
                "cameras": [{k: c.get(k) for k in ("id", "name", "enabled", "yolo")} for c in self.cfg["cameras"]],
                "yolo_tools": self.cfg["yolo_tools"], "dino_tools": self.cfg["dino_tools"],
                "overlay_hold_s": self.cfg["overlay_hold_s"], "dry_run": self.args.dry_run,
                "video_transport": "mjpeg",
                "online": self.online if self.agent is not None else None},
                "client": dict(info),
                "queue": self.queue_state(),
                "history": self.history})
            self.broadcast_queue()
            async for m in ws:
                if m.type != WSMsgType.TEXT:
                    continue
                try:
                    d = json.loads(m.data)
                except ValueError:
                    continue
                if not isinstance(d, dict):
                    continue
                await self._on_ws_message(ws, d)
        finally:
            self._ws_no_video.discard(ws)
            self._yolo_watchers.discard(ws)
            self._clients_info.pop(ws, None)
            self.hub.clients.discard(ws)
            self.broadcast_queue()
        return ws

    async def _on_ws_message(self, ws, d: dict) -> None:
        info = self._client_info(ws)
        msg_type = d.get("type")
        text = d.get("text") if isinstance(d.get("text"), str) else ""
        busy = self.busy()
        if msg_type == "identify":
            cid = _sanitize_client_id(d.get("client_id"))
            if cid:
                info["client_id"] = cid
            fallback = f"操作員-{info['client_id'][:4].upper()}"
            info["name"] = _sanitize_name(d.get("name"), fallback)
            for item in self.queue:
                if item.get("client_id") == info["client_id"]:
                    item["name"] = info["name"]
            if self.current_task and self.current_task.get("client_id") == info["client_id"]:
                self.current_task["name"] = info["name"]
            await self.hub.send(ws, {"type": "identified", "client": dict(info)})
            self.broadcast_queue()
        elif msg_type == "estop":
            asyncio.ensure_future(self.estop(by_name=info["name"]))
        elif msg_type == "estop_release":
            self.estop_release(by_name=info["name"])
        elif msg_type == "yolo_always":
            if d.get("enabled"):
                self._yolo_watchers.add(ws)
                asyncio.ensure_future(self._wake_yolo_once())
            else:
                self._yolo_watchers.discard(ws)
        elif msg_type == "stop":
            if not busy:
                return
            is_owner = bool(self.current_task and self.current_task.get("client_id") == info["client_id"])
            force = bool(d.get("force"))
            if is_owner or force:
                self._request_stop(by_name=info["name"], forced=(not is_owner))
            else:
                cur = self.current_task or {}
                await self.hub.send(ws, {
                    "type": "stop_confirm",
                    "owner": cur.get("name") or "其他操作員",
                    "text": cur.get("text") or "",
                })
        elif msg_type == "queue_cancel":
            qid = d.get("id")
            idx = next((i for i, item in enumerate(self.queue) if item["id"] == qid), None)
            if idx is None:
                return
            item = self.queue[idx]
            is_owner = item.get("client_id") == info["client_id"]
            if not (is_owner or d.get("force")):
                await self.hub.send(ws, {"type": "busy", "text": f"這筆是 {item['name']} 排的，不能直接取消"})
                return
            self.queue.pop(idx)
            if not self.queue:
                self.queue_paused = False
                self.queue_pause_reason = ""
            self.on_log(f"[ui] {info['name']} 取消了排隊任務：{item['text']}")
            self.broadcast_queue()
        elif msg_type == "queue_resume":
            if self.estopped:
                await self.hub.send(ws, {"type": "busy", "text": "緊急停止中；要先按「解除急停」才能繼續排隊"})
                return
            if not self.queue:
                self.queue_paused = False
                self.queue_pause_reason = ""
                self.broadcast_queue()
                return
            self.queue_paused = False
            self.queue_pause_reason = ""
            self.push({"type": "sys", "t": time.time(), "text": f"{info['name']} 已恢復排隊"})
            if not busy:
                self._start_next_from_queue()
            else:
                self.broadcast_queue()
        elif msg_type == "queue_clear":
            n = self._clear_queue()
            if n:
                self.push({"type": "sys", "t": time.time(), "text": f"{info['name']} 已清空排隊（取消 {n} 筆）"})
            self.broadcast_queue()
        elif msg_type == "map_goal":
            await self._map_goal(ws, info, d)
        elif msg_type == "prompt" and text.strip():
            clean = text.strip()
            if busy and is_stop(clean):
                is_owner = bool(self.current_task and self.current_task.get("client_id") == info["client_id"])
                if is_owner:
                    self._request_stop(by_name=info["name"], forced=False)
                else:
                    cur = self.current_task or {}
                    await self.hub.send(ws, {
                        "type": "stop_confirm",
                        "owner": cur.get("name") or "其他操作員",
                        "text": cur.get("text") or "",
                    })
                return
            if self.estopped:
                await self.hub.send(ws, {"type": "busy", "text": "緊急停止中；要先按「解除急停」才能下指令"})
            elif self.agent is None:
                await self.hub.send(ws, {"type": "busy", "text": "agent 還在啟動，請過幾秒再試"})
            elif busy or self.queue_paused or self.queue:
                max_total = int(self.cfg.get("queue_max_total", DEFAULT_QUEUE_MAX_TOTAL))
                max_user = int(self.cfg.get("queue_max_per_user", DEFAULT_QUEUE_MAX_PER_USER))
                user_count = sum(1 for item in self.queue if item.get("client_id") == info["client_id"])
                if len(self.queue) >= max_total:
                    await self.hub.send(ws, {"type": "busy", "text": f"排隊已滿（最多 {max_total} 筆），請稍候再試"})
                elif user_count >= max_user:
                    await self.hub.send(ws, {"type": "busy", "text": f"你最多只能同時排隊 {max_user} 筆指令"})
                else:
                    item = {
                        "id": self._next_queue_id,
                        "text": clean,
                        "client_id": info["client_id"],
                        "name": info["name"],
                        "t": time.time(),
                    }
                    self._next_queue_id += 1
                    self.queue.append(item)
                    pos = len(self.queue)
                    note = "（佇列目前暫停中，按「繼續下一筆」才會執行）" if self.queue_paused else ""
                    await self.hub.send(ws, {"type": "busy", "text": f"已加入排隊（第 {pos} 位）：{clean}{note}"})
                    self.broadcast_queue()
            else:
                self._start_user_turn(clean, client_id=info["client_id"], name=info["name"])

    async def _map_goal(self, ws, info: dict, d: dict) -> None:
        """網頁展開的地圖上點了一個點、按了送出：不問模型，直接 go_to_pose，車頭朝行進方向。
        跟打字下指令一樣會被「停」和 E-STOP 中斷；車子忙、有排隊、急停、沒連上就不送（不排隊：點的目標過一陣子就不準了）。"""
        if self.estopped:
            why = "緊急停止中；要先按「解除急停」才能送目標"
        elif self.agent is None or not self.online or self.be is None:
            why = "車子沒連上，不能送地圖目標"
        elif self.busy() or self.queue:
            why = "車子正在執行任務（或還有排隊），地圖目標沒有送出；先按停或等它做完"
        else:
            why = None
        if why is None:
            try:
                x, y, yaw = map_goal(self.be._pose(), d.get("x"), d.get("y"),
                                     float((self.cfg.get("minimap") or {}).get("goal_min_dist_m", 0.3)))
            except ValueError as e:
                why = str(e)
        if why is not None:
            await self.hub.send(ws, {"type": "busy", "text": why})
            return
        text = f"地圖點選目標 ({x:.2f}, {y:.2f})，車頭朝 {yaw:.0f}°"
        self.on_log(f"[ui] {info['name']} {text}")
        self._start_user_turn(text, client_id=info["client_id"], name=info["name"],
                              action=OperatorAction(skill="go_to_pose", reason="operator picked this point on the "
                                                    "map in the UI", x=x, y=y, yaw_deg=yaw))


async def _close(be) -> None:
    try:
        await be.__aexit__(None, None, None)
    except Exception:
        pass


async def _retire(agent: RobotAgent) -> None:
    """換下來的 agent：等被停掉的巡檢在背景描述完照片（它們用的是舊的記憶庫），再關資料庫。"""
    from robot.skills import patrol
    while patrol.BACKGROUND:
        await asyncio.gather(*list(patrol.BACKGROUND), return_exceptions=True)
    agent.s.close()


def _shrink(raw: bytes, maxw: int, q: int, PILImage):
    im = PILImage.open(io.BytesIO(raw))                      # 只讀標頭，還沒解碼
    sw, sh = im.size
    if sw <= maxw:                                           # 車上已經縮好（ui_video_node）：原樣轉送
        return raw, sw, sh, sw, sh
    im.load()
    if sw > maxw:
        im = im.resize((maxw, round(sh * maxw / sw)))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=q)
    return buf.getvalue(), im.size[0], im.size[1], sw, sh


async def index(_request):
    return web.FileResponse(STATIC / "index.html")


RUNS_FILES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


async def runs_file(request: web.Request) -> web.FileResponse:
    """/runs/...：只給照片（look、DINO、巡檢）。以前整個 runs/ 都能下載，包括 memory.db、schedules.db、
    agent 紀錄（2026-12-07）。"""
    base = (ROOT / "runs").resolve()
    p = (base / request.match_info["path"]).resolve()
    if p.suffix.lower() not in RUNS_FILES or not p.is_relative_to(base) or not p.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(p)


def host_ok(host: str) -> bool:
    """網址的主機是 IP、localhost、*.localhost、*.local（同網段 mDNS）才給開。一般網域名稱擋掉：DNS rebinding
    （惡意網域先指到攻擊者的伺服器、再改指 127.0.0.1）會讓瀏覽器以為是同一個網站，能讀這裡的資料、連 /ws 開車。"""
    name = (urlsplit("//" + host).hostname or "").rstrip(".").lower()
    if name == "localhost" or name.endswith((".localhost", ".local")):
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


@web.middleware
async def local_only(request, handler):
    if not host_ok(request.host):
        return web.Response(status=403, text="open the NOOA console by IP address or localhost")
    return await handler(request)


@web.middleware
async def no_cache(request, handler):                             # 改了 UI 檔案，重新整理就看得到
    resp = await handler(request)
    if request.path == "/" or request.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


def build_app(a: App) -> web.Application:
    """網頁的路由（不含啟動、關閉：main 加）。測試直接用這個。"""
    app = web.Application(middlewares=[local_only, no_cache])
    app.router.add_get("/", index)
    app.router.add_get("/ws", a.handle_ws)
    app.router.add_get("/stream/{cam}", a.handle_stream)
    app.router.add_get("/minimap/map.png", a.handle_minimap_png)
    app.router.add_static("/static", STATIC)
    app.router.add_get("/runs/{path:.+}", runs_file)              # look／DINO／巡檢的照片
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="NOOA AMR agent 網頁 UI")
    ap.add_argument("--url", default=None, help="rosbridge（預設用 perceptor.yaml 的設定）")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 讓同網段的電腦也能開（用 IP 開；沒有登入，小心）")
    ap.add_argument("--dry-run", action="store_true", help="agent 只規劃、不動車")
    args = ap.parse_args()
    a = App(args)
    app = build_app(a)
    (ROOT / "runs").mkdir(exist_ok=True)
    app.on_startup.append(a.start)
    app.on_cleanup.append(a.stop)
    os.chdir(ROOT)                                                 # agent 的 runs/、perceptor.yaml 都以這裡為準
    print(f"NOOA AMR UI：http://{args.host}:{args.port}  （dry-run={args.dry_run}）", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()

"""Mac 端：透過 SSH 呼叫車上的 bagctl.py 開始／停止／查詢錄 bag，並持續送心跳。

  SshBagCtl     真車：ssh mic-732@... python3 ~/nooa_mapping/bagctl.py ...（第一次 start 前把 bagctl.py 複製過去）
  LocalBagCtl   測試和 --fake：在本機跑同一支 bagctl.py，docker 換成 robot/test/fake_car/docker
  DryBagCtl     --dry-run：只記下會送什麼指令，不碰車子

BagRecorder 包住上面任一個：
  - start 成功後開一個背景心跳（每 heartbeat_s 秒一次）。Mac 當掉、網路斷掉時心跳停了，
    車上的 watchdog 超過 heartbeat_timeout_s 就自己停止錄製。
  - 心跳順便帶回最新狀態，health() 用它判斷「現在可不可以移動」（不用每次都多連一次 SSH）。
  - stop() 一定要確認車上回報 stopped 才算停了；stop_sync() 給 atexit 用。
"""
from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

from robot.backend import RobotError

BAGCTL = Path(__file__).with_name("bagctl.py")


class BagCtlError(RobotError):
    pass


def _parse(stdout: str, stderr: str, rc: int) -> dict:
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    return {"ok": False, "error": f"bagctl gave no JSON (exit {rc}): {(stdout + stderr)[-400:]}"}


class _CtlBase:
    """call(*args) → bagctl 回的 dict（一定有 ok）。"""

    def argv(self, *args: str) -> list[str]:
        raise NotImplementedError

    async def install(self) -> None:
        pass

    def _env(self) -> dict | None:
        return None

    async def call(self, *args: str, timeout: float = 60.0) -> dict:
        p = await asyncio.create_subprocess_exec(*self.argv(*args), stdout=asyncio.subprocess.PIPE,
                                                 stderr=asyncio.subprocess.PIPE, stdin=asyncio.subprocess.DEVNULL,
                                                 env=self._env())
        try:
            out, err = await asyncio.wait_for(p.communicate(), timeout)
        except asyncio.TimeoutError:
            p.kill()
            await p.wait()
            return {"ok": False, "error": f"bagctl {args[0]} timed out after {timeout:.0f} s"}
        return _parse(out.decode(errors="replace"), err.decode(errors="replace"), p.returncode)

    def call_sync(self, *args: str, timeout: float = 90.0) -> dict:
        try:
            r = subprocess.run(self.argv(*args), capture_output=True, text=True, timeout=timeout,
                               stdin=subprocess.DEVNULL, env=self._env())
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"bagctl {args[0]} timed out"}
        return _parse(r.stdout, r.stderr, r.returncode)


class SshBagCtl(_CtlBase):
    def __init__(self, host: str, remote_dir: str = "~/nooa_mapping", container: str | None = None,
                 control_path: str | None = None):
        self.host = host
        self.remote_dir = remote_dir.rstrip("/")
        self.container = container
        cp = control_path or str(Path.home() / ".ssh" / "nooa-mapping-%r@%h:%p")
        self.ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ControlMaster=auto",
                    "-o", f"ControlPath={cp}", "-o", "ControlPersist=120", host]

    def _remote_py(self) -> str:
        return f"{self.remote_dir}/bagctl.py"

    def argv(self, *args: str) -> list[str]:
        g = ["--container", self.container] if self.container else []
        cmd = " ".join(["python3", self._remote_py()] + [shlex.quote(a) for a in g + list(args)])
        return self.ssh + [cmd]

    async def install(self) -> None:
        """把 bagctl.py 放到車上 ~/nooa_mapping/（只動這個資料夾，不碰其他檔案）。"""
        data = BAGCTL.read_bytes()
        p = await asyncio.create_subprocess_exec(
            *self.ssh, f"mkdir -p {self.remote_dir} && cat > {self._remote_py()}.new && "
                       f"mv {self._remote_py()}.new {self._remote_py()}",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(p.communicate(data), 30)
        if p.returncode != 0:
            raise BagCtlError(f"Could not copy bagctl.py to {self.host}: {err.decode(errors='replace')[-300:]}")


class LocalBagCtl(_CtlBase):
    """本機跑 bagctl.py（測試、--fake）。global_args 例如 --state、--docker 指到假的 docker。"""

    def __init__(self, global_args: list[str], env: dict | None = None):
        self.global_args = list(global_args)
        self.env = env

    def argv(self, *args: str) -> list[str]:
        return [sys.executable, str(BAGCTL)] + self.global_args + list(args)

    def _env(self) -> dict | None:
        if not self.env:
            return None
        import os
        return {**os.environ, **self.env}


class DryBagCtl(_CtlBase):
    """--dry-run：不連車，只記下會送的指令。"""

    def __init__(self):
        self.sent: list[list[str]] = []

    async def call(self, *args: str, timeout: float = 60.0) -> dict:
        self.sent.append(list(args))
        return {"ok": True, "dry_run": True, "status": {"state": "idle"}}

    def call_sync(self, *args: str, timeout: float = 90.0) -> dict:
        return {"ok": True, "dry_run": True, "status": {"state": "idle"}}


class BagRecorder:
    def __init__(self, ctl: _CtlBase, cfg: dict, log=print):
        self.ctl = ctl
        self.cfg = cfg
        self.log = log
        self.name: str | None = None          # 這次 agent 開始的 bag（只停自己開的）
        self.last: dict = {"state": "idle"}   # 最近一次車上回報的狀態
        self.last_at = 0.0
        self._hb: asyncio.Task | None = None
        self.beat_failures = 0
        self.installed = False

    @property
    def active(self) -> bool:
        return self.name is not None

    async def start(self, name: str) -> dict:
        b = self.cfg
        if self.active:
            raise BagCtlError(f"Already recording {self.name}.")
        if not self.installed:
            await self.ctl.install()
            self.installed = True
        r = await self.ctl.call("start", name, *b["topics"], "--max-s", str(b["max_s"]), "--max-gb", str(b["max_gb"]),
                                "--reserve-gb", str(b["reserve_gb"]), "--hb-timeout-s",
                                str(b.get("heartbeat_timeout_s", 30)), timeout=90)
        self._remember(r)
        if not r.get("ok"):
            raise BagCtlError(f"Recording did not start: {r.get('error')}")
        self.name = name
        self._hb = asyncio.create_task(self._heartbeat())
        self.log(f"[bag] 開始錄製 {name}")
        return self.last

    async def _heartbeat(self) -> None:
        period = self.cfg.get("heartbeat_s", 5)
        while True:
            await asyncio.sleep(period)
            r = await self.ctl.call("beat", timeout=max(10, period * 2))
            if r.get("ok"):
                self.beat_failures = 0
                self._remember(r)
                if self.last.get("state") != "recording":
                    self.log(f"[bag] 車上已經停止錄製：{self.last.get('stop_reason')}")
            else:
                self.beat_failures += 1
                self.log(f"[bag] 心跳失敗 {self.beat_failures} 次：{r.get('error')}")

    def _remember(self, r: dict) -> None:
        if isinstance(r.get("status"), dict):
            self.last = r["status"]
            self.last_at = time.monotonic()

    async def status(self) -> dict:
        r = await self.ctl.call("status", timeout=30)
        self._remember(r)
        if not r.get("ok"):
            raise BagCtlError(f"Could not read recording status: {r.get('error')}")
        return self.last

    def health(self) -> str | None:
        """None = 錄製正常，可以移動；否則回傳原因（移動前、行進中每個 waypoint 都檢查）。"""
        st = self.last
        if not self.active:
            return "not recording (start the bag first)"
        if st.get("state") != "recording":
            return f"recording is {st.get('state')} ({st.get('stop_reason') or st.get('error') or 'unknown'})"
        age = time.monotonic() - self.last_at
        if age > self.cfg.get("heartbeat_s", 5) * 3 + 5:
            return f"no fresh status from the car for {age:.0f} s (network?)"
        rate = st.get("rate_mb_s")
        if st.get("elapsed_s", 0) >= self.cfg.get("rate_warmup_s", 6) and rate is not None \
                and rate < self.cfg.get("min_rate_mb_s", 35):
            return (f"bag is growing at only {rate} MB/s (expected about {self.cfg.get('expected_rate_mb_s', 69)}); "
                    "camera frames are probably being dropped")
        left_s = st.get("max_s", 0) - st.get("elapsed_s", 0)
        if left_s < self.cfg.get("min_time_left_s", 20):
            return f"recording time almost used up ({left_s:.0f} s left)"
        left_gb = st.get("max_gb", 0) - st.get("size_gb", 0)
        if left_gb < self.cfg.get("min_gb_left", 2):
            return f"recording size almost at the cap ({left_gb:.1f} GB left)"
        return None

    def budget_left(self) -> tuple[float, float]:
        """(還能錄幾秒, 還能錄幾 GB)。沒在錄時回傳整份上限。"""
        b = self.cfg
        if not self.active:
            return float(b["max_s"]), float(b["max_gb"])
        st = self.last
        return st.get("max_s", b["max_s"]) - st.get("elapsed_s", 0), st.get("max_gb", b["max_gb"]) - st.get("size_gb", 0)

    async def wait_healthy(self, timeout: float) -> str | None:
        """剛開始錄時等到速率量得出來而且正常；回傳 None 或原因。"""
        t_end = time.monotonic() + timeout
        why = self.health()
        while time.monotonic() < t_end:
            try:
                await self.status()
            except BagCtlError as e:
                why = str(e)
            else:
                why = self.health()
                if why is None and self.last.get("rate_mb_s") is not None:
                    return None
            await asyncio.sleep(1.0)
        return why

    async def stop(self, reason: str = "agent finished") -> dict:
        if self._hb:
            self._hb.cancel()
            self._hb = None
        if not self.active:
            return self.last
        r = await self.ctl.call("stop", "--reason", reason, timeout=120)
        self._remember(r)
        if not r.get("ok") or self.last.get("state") != "stopped":
            raise BagCtlError(f"Recording {self.name} did not confirm stop: {r.get('error') or self.last}")
        self.log(f"[bag] 已停止 {self.name}：{self.last.get('size_gb')} GB、{self.last.get('elapsed_s')} s、"
                 f"原因 {self.last.get('stop_reason')}")
        self.name = None
        return self.last

    def stop_sync(self) -> None:
        """atexit 用：程式要結束了，event loop 可能已經不在。"""
        if not self.active:
            return
        r = self.ctl.call_sync("stop", "--reason", "agent process exited (atexit)")
        self._remember(r)
        if r.get("ok"):
            self.name = None
        else:
            print(f"!!! 錄製 {self.name} 可能還在車上跑：{r.get('error')}。請在 MIC 上執行 "
                  "python3 ~/nooa_mapping/bagctl.py stop", file=sys.stderr)

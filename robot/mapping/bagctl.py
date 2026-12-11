#!/usr/bin/env python3
"""車上（MIC-732 host）的錄 bag 控制程式：建圖 agent 透過 SSH 呼叫它。只用標準函式庫，Python 3.10 可跑。

  python3 bagctl.py start NAME --max-s 600 --max-gb 80 --reserve-gb 100 TOPIC [TOPIC ...]
  python3 bagctl.py status        # 目前錄製狀態（JSON 一行）
  python3 bagctl.py beat          # agent 的心跳：太久沒收到，watchdog 會自己停止錄製
  python3 bagctl.py stop          # SIGINT → mcap 正常收尾，確認程式結束

錄製本身照相機 session 的做法：在 Isaac container 裡用 `docker exec -u admin` 跑
`timeout -s INT -k 30 <max_s> ros2 bag record -s mcap -o <dir> <topics>`，並設定 64 MB 共享記憶體的
Fast DDS profile（沒設的話大影像會掉幀，見 amr_perceptor_bringup docs/zedx_perceptor_20261130.md）。

一定停得下來（車上自己管，不靠 Mac）：
  1. `timeout` 到時間送 SIGINT，30 秒內沒結束再 SIGKILL。
  2. watchdog（start 時另外開的背景程式）每 2 秒檢查：大小超過上限、剩餘空間低於保留量、
     agent 心跳太久沒更新（Mac 當掉或網路斷掉），任一條成立就停止錄製，並記下原因。
不改車上任何既有的腳本或設定；狀態檔都在 ~/nooa_mapping/state/。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,80}$")
TOPIC_RE = re.compile(r"^/[A-Za-z0-9_/]{1,200}$")
GB = 1e9


# ── 小工具 ──────────────────────────────────────────────────────
def out(d: dict, code: int = 0) -> None:
    print(json.dumps(d, ensure_ascii=False))
    sys.exit(code)


def read_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def recording_identity(cur: dict | None) -> tuple[str, float, str, str] | None:
    """Stable identity of the recording represented by current.json."""
    if not isinstance(cur, dict):
        return None
    keys = ("name", "started", "out_host", "out_ctr")
    if not all(k in cur for k in keys):
        return None
    return cur["name"], cur["started"], cur["out_host"], cur["out_ctr"]


def write_json(p: Path, d: dict) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False))
    os.replace(tmp, p)


def dir_size(p: Path) -> int:
    total = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.stat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # 已結束但還沒被回收的 zombie 也算結束
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


class Ctl:
    def __init__(self, a):
        self.a = a
        self.state = Path(os.path.expanduser(a.state))
        self.state.mkdir(parents=True, exist_ok=True)
        self.rec_host = Path(os.path.expanduser(a.rec_root_host))
        self.cur_p = self.state / "current.json"
        self.end_p = self.state / "ended.json"
        self.run_p = self.state / "runner.json"
        self.watch_p = self.state / "watch.json"
        self.reason_p = self.state / "stop_reason.txt"
        self.hb_p = self.state / "heartbeat"
        self.log_p = self.state / "record.log"

    # ── container ──
    def ros_prefix(self) -> str:
        prof = shlex.quote(self.a.profile)
        return ("source /opt/ros/humble/setup.bash >/dev/null 2>&1; "
                f"source {shlex.quote(self.a.ws_ctr)}/install/setup.bash >/dev/null 2>&1; "
                f"export ROS_DOMAIN_ID={int(self.a.domain)} FASTRTPS_DEFAULT_PROFILES_FILE={prof}; "
                f"test -f {prof} || {{ echo 'Fast DDS profile missing: {self.a.profile}'; exit 3; }}; ")

    def dexec(self, inner: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
        return subprocess.run([self.a.docker, "exec", "-u", "admin", self.a.container, "bash", "-c", inner],
                              capture_output=True, text=True, timeout=timeout)

    def pidfile(self, name: str) -> str:
        return f"/tmp/nooa_rec_{name}.pid"

    # ── 狀態 ──
    def status(self) -> dict:
        cur = read_json(self.cur_p)
        if cur is None:
            return {"state": "idle"}
        end = read_json(self.end_p)
        run = read_json(self.run_p) or {}
        out_host = Path(cur["out_host"])
        size = dir_size(out_host) if out_host.exists() else 0
        now = time.time()
        samples = (read_json(self.watch_p) or {}).get("samples", [])
        rate = None
        if samples:
            t0, s0 = samples[0]
            if now - t0 > 1.0:
                rate = (size - s0) / (now - t0) / 1e6
        try:
            hb_age = now - self.hb_p.stat().st_mtime
        except OSError:
            hb_age = None
        if end is not None:
            state = "stopped"
        elif alive(run.get("pid")):
            state = "recording"
        else:
            state = "lost"          # 管理錄製的背景程式不見了（例如車子重開），狀態不明
        d = {"state": state, "name": cur["name"], "out": cur["out_host"],
             "elapsed_s": round((end or {}).get("ended", now) - cur["started"], 1),
             "size_gb": round(size / GB, 3), "rate_mb_s": None if rate is None else round(rate, 1),
             "free_gb": round(shutil.disk_usage(self.rec_host).free / GB, 1),
             "heartbeat_age_s": None if hb_age is None else round(hb_age, 1),
             "max_s": cur["max_s"], "max_gb": cur["max_gb"], "topics": cur["topics"]}
        if end is not None:
            d["exit_code"] = end.get("exit_code")
            d["stop_reason"] = self.reason_p.read_text().strip() if self.reason_p.exists() else "ended by itself"
            d["metadata_ok"] = (out_host / "metadata.yaml").exists()
        if state != "stopped" and self.log_p.exists():
            d["log_tail"] = self.log_p.read_text(errors="replace")[-600:]
        return d

    # ── start ──
    def start(self) -> None:
        a = self.a
        if not NAME_RE.match(a.name):
            out({"ok": False, "error": f"bad bag name {a.name!r}"}, 2)
        bad = [t for t in a.topics if not TOPIC_RE.match(t)]
        if bad or not a.topics:
            out({"ok": False, "error": f"bad topic names {bad or 'none given'}"}, 2)
        st = self.status()
        if st["state"] in ("recording", "lost"):
            out({"ok": False, "error": f"another recording is {st['state']}: {st.get('name')}", "status": st}, 2)
        out_host = self.rec_host / a.name
        if out_host.exists():
            out({"ok": False, "error": f"{out_host} already exists"}, 2)
        free = shutil.disk_usage(self.rec_host).free / GB
        need = a.max_gb + a.reserve_gb
        if free < need:
            out({"ok": False, "error": f"not enough disk space: {free:.1f} GB free, need {a.max_gb:g} GB for this "
                                       f"bag + {a.reserve_gb:g} GB reserve = {need:g} GB"}, 2)
        # 要錄的 topic 現在都要有人在發，不然錄出來的 bag 不能建圖
        try:
            r = self.dexec(self.ros_prefix() + "timeout 25 ros2 topic list --no-daemon --spin-time 3", timeout=40)
        except subprocess.TimeoutExpired:
            out({"ok": False, "error": "ros2 topic list timed out in the container"}, 2)
        if r.returncode != 0:
            out({"ok": False, "error": f"ros2 topic list failed (exit {r.returncode}): {(r.stdout + r.stderr)[-300:]}"}, 2)
        have = set(r.stdout.split())
        missing = [t for t in a.topics if t not in have]
        if missing:
            out({"ok": False, "error": f"topics not published right now: {missing}"}, 2)

        # 上一次的狀態檔收進 history/
        if self.cur_p.exists():
            old = read_json(self.cur_p) or {}
            hist = self.state / "history" / f"{old.get('name', 'unknown')}_{int(time.time())}"
            hist.mkdir(parents=True, exist_ok=True)
            for p in (self.cur_p, self.end_p, self.run_p, self.watch_p, self.reason_p, self.log_p):
                if p.exists():
                    os.replace(p, hist / p.name)
        cur = {"name": a.name, "started": time.time(), "max_s": int(a.max_s), "max_gb": a.max_gb,
               "reserve_gb": a.reserve_gb, "hb_timeout_s": a.hb_timeout_s, "topics": a.topics,
               "out_host": str(out_host), "out_ctr": f"{a.rec_root_ctr.rstrip('/')}/{a.name}"}
        write_json(self.cur_p, cur)
        self.hb_p.touch()
        me = [sys.executable, os.path.abspath(__file__)] + self.global_args()
        for sub in ("_run", "_watch"):
            subprocess.Popen(me + [sub], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)
        # 等它真的開始寫檔
        t_end = time.time() + a.start_wait_s
        while time.time() < t_end:
            time.sleep(0.5)
            if not self.run_p.exists() and not self.end_p.exists():
                continue                       # 背景程式還沒起來
            st = self.status()
            if st["state"] != "recording":
                out({"ok": False, "error": "recorder exited right after starting", "status": st}, 1)
            if st["size_gb"] > 0:
                out({"ok": True, "status": st})
        self.stop("recorder wrote nothing within %.0f s of starting" % a.start_wait_s, quiet=True)
        out({"ok": False, "error": f"no data written within {a.start_wait_s:.0f} s; recording stopped",
             "status": self.status()}, 1)

    def global_args(self) -> list[str]:
        a = self.a
        return ["--state", str(self.state), "--rec-root-host", str(self.rec_host), "--rec-root-ctr", a.rec_root_ctr,
                "--ws-ctr", a.ws_ctr, "--container", a.container, "--docker", a.docker, "--profile", a.profile,
                "--domain", str(a.domain)]

    # ── 背景：跑錄製 ──
    def _run(self) -> None:
        cur = read_json(self.cur_p)
        inner = (self.ros_prefix() + f"echo $$ > {self.pidfile(cur['name'])}; "
                 f"exec timeout -s INT -k 30 {int(cur['max_s'])} ros2 bag record -s mcap -o "
                 f"{shlex.quote(cur['out_ctr'])} " + " ".join(shlex.quote(t) for t in cur["topics"]))
        with open(self.log_p, "ab") as log:
            p = subprocess.Popen([self.a.docker, "exec", "-u", "admin", self.a.container, "bash", "-c", inner],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write_json(self.run_p, {"pid": os.getpid(), "child": p.pid})
            rc = p.wait()
        try:
            self.dexec(f"rm -f {self.pidfile(cur['name'])}", timeout=15)
        except Exception:
            pass
        write_json(self.end_p, {"exit_code": rc, "ended": time.time()})

    # ── 背景：watchdog ──
    def _watch(self) -> None:
        cur = read_json(self.cur_p)
        identity = recording_identity(cur)
        if identity is None:
            return
        out_host = Path(cur["out_host"])
        samples: list = []
        while not self.end_p.exists():
            current = read_json(self.cur_p)
            if recording_identity(current) != identity:
                return
            now = time.time()
            size = dir_size(out_host) if out_host.exists() else 0
            samples = [s for s in samples if now - s[0] <= 6.0] + [[now, size]]
            write_json(self.watch_p, {"samples": samples})
            free = shutil.disk_usage(self.rec_host).free / GB
            try:
                hb_age = now - self.hb_p.stat().st_mtime
            except OSError:
                hb_age = 1e9
            why = None
            if size / GB >= cur["max_gb"]:
                why = f"size cap reached ({size / GB:.2f} GB >= {cur['max_gb']:g} GB)"
            elif free < cur["reserve_gb"]:
                why = f"free disk space below reserve ({free:.1f} GB < {cur['reserve_gb']:g} GB)"
            elif hb_age > cur["hb_timeout_s"]:
                why = f"no heartbeat from the agent for {hb_age:.0f} s"
            elif now - cur["started"] > cur["max_s"] + 45:
                why = "time cap passed but the recorder is still running"
            if why:
                self.stop("watchdog: " + why, quiet=True, expected=cur)
                return
            time.sleep(self.a.watch_period_s)

    # ── stop ──
    def stop(self, reason: str = "requested", quiet: bool = False, expected: dict | None = None) -> dict:
        cur = read_json(self.cur_p)
        if expected is not None and recording_identity(cur) != recording_identity(expected):
            st = self.status()
            if quiet:
                return st
            out({"ok": True, "status": st})
        if cur is None or self.end_p.exists():
            st = self.status()
            if quiet:
                return st
            out({"ok": True, "status": st})
        if not self.reason_p.exists():
            self.reason_p.write_text(reason)
        pf = self.pidfile(cur["name"])
        sent = False
        for _ in range(10):                    # 剛 start 時 pid 檔可能還沒寫
            try:
                r = self.dexec(f'test -s {pf} && kill -INT "$(cat {pf})"', timeout=15)
                if r.returncode == 0:
                    sent = True
                    break
            except subprocess.TimeoutExpired:
                pass
            if self.end_p.exists():
                break
            time.sleep(0.5)
        t_end = time.time() + self.a.stop_grace_s
        while time.time() < t_end and not self.end_p.exists():
            time.sleep(0.3)
        if not self.end_p.exists():
            try:
                self.dexec(f'test -s {pf} && kill -TERM "$(cat {pf})"', timeout=15)
            except subprocess.TimeoutExpired:
                pass
            t_end = time.time() + 10
            while time.time() < t_end and not self.end_p.exists():
                time.sleep(0.3)
        st = self.status()
        ok = st["state"] == "stopped"
        st["signal_sent"] = sent
        if quiet:
            return st
        out({"ok": ok, "status": st, **({} if ok else {"error": "recorder did not stop; check the car"})},
            0 if ok else 1)
        return st


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--state", default="~/nooa_mapping/state")
    p.add_argument("--rec-root-host", default="~/workspaces/isaac_ros-dev/recordings")
    p.add_argument("--rec-root-ctr", default="/workspaces/isaac_ros-dev/recordings")
    p.add_argument("--ws-ctr", default="/workspaces/isaac_ros-dev")
    p.add_argument("--container", default="isaac_ros_dev-aarch64-saetest3-container")
    p.add_argument("--docker", default="docker")
    p.add_argument("--profile",
                   default="/workspaces/isaac_ros-dev/src/amr_perceptor_bringup/config/fastdds_large_shm.xml")
    p.add_argument("--domain", type=int, default=99)
    p.add_argument("--watch-period-s", type=float, default=2.0)
    p.add_argument("--stop-grace-s", type=float, default=45.0)
    p.add_argument("--start-wait-s", type=float, default=15.0)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("name")
    s.add_argument("topics", nargs="+")
    s.add_argument("--max-s", type=float, required=True)
    s.add_argument("--max-gb", type=float, required=True)
    s.add_argument("--reserve-gb", type=float, required=True)
    s.add_argument("--hb-timeout-s", type=float, default=30.0)
    sp = sub.add_parser("stop")
    sp.add_argument("--reason", default="requested")
    for name in ("status", "beat", "_run", "_watch"):
        sub.add_parser(name)
    a = p.parse_args(argv)
    c = Ctl(a)
    if a.cmd == "start":
        c.start()
    elif a.cmd == "status":
        out({"ok": True, "status": c.status()})
    elif a.cmd == "beat":
        c.hb_p.touch()
        st = c.status()
        out({"ok": True, "status": st})
    elif a.cmd == "stop":
        c.stop(a.reason[:200])
    elif a.cmd == "_run":
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        c._run()
    elif a.cmd == "_watch":
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        c._watch()


if __name__ == "__main__":
    main()

"""Deterministic regression for bagctl watchdog ownership on a slow fake car."""
from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path

from robot.mapping.bag import LocalBagCtl
from robot.mapping.fakecar import FakeCar

ROOT = Path("runs/test_bagctl_watchdog")
TOPICS = [
    "/zed_48131268/zed_node/left/gray/rect/image",
    "/tf_static",
]


async def test_stale_watchdog_does_not_stop_next_recording() -> None:
    shutil.rmtree(ROOT, ignore_errors=True)
    car = FakeCar(ROOT, TOPICS, rate_bps=1.5e6, fast=False)
    car.global_args += [
        "--watch-period-s", "3",
        "--stop-grace-s", "2",
        "--start-wait-s", "8",
    ]
    ctl = LocalBagCtl(car.global_args, car.env)

    old = await ctl.call(
        "start", "old", *TOPICS,
        "--max-s", "60", "--max-gb", "1", "--reserve-gb", "0",
        "--hb-timeout-s", "0.5",
        timeout=30,
    )
    assert old.get("ok"), old
    stopped_old = await ctl.call("stop", "--reason", "old recording done", timeout=20)
    assert stopped_old.get("status", {}).get("state") == "stopped", stopped_old

    new = await ctl.call(
        "start", "new", *TOPICS,
        "--max-s", "60", "--max-gb", "0.006", "--reserve-gb", "0",
        "--hb-timeout-s", "60",
        timeout=30,
    )
    assert new.get("ok"), new

    current = json.loads((car.state / "current.json").read_text())
    assert current["name"] == "new", current
    assert current["max_gb"] == 0.006, current
    assert current["hb_timeout_s"] == 60.0, current

    status = None
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        response = await ctl.call("status", timeout=10)
        status = response.get("status")
        assert isinstance(status, dict), response
        if status["state"] == "stopped":
            break
        await asyncio.sleep(0.5)

    assert status is not None and status["state"] == "stopped", status
    assert status["name"] == "new", status
    assert status["max_gb"] == 0.006, status
    assert "size cap" in status["stop_reason"], status
    assert "heartbeat" not in status["stop_reason"], status
    assert status["metadata_ok"], status


async def main() -> None:
    await test_stale_watchdog_does_not_stop_next_recording()
    print("bagctl watchdog regression passed")


if __name__ == "__main__":
    asyncio.run(main())

"""在本機搭一台「假的 MIC」給 bagctl.py 用（測試和 --fake）：假的 docker / ros2 / timeout 在 fake_car/。"""
from __future__ import annotations

from pathlib import Path

FAKE_BIN = Path(__file__).with_name("fake_car")
CONTAINER = "isaac_ros_dev-aarch64-saetest3-container"
PROFILE_REL = "src/amr_perceptor_bringup/config/fastdds_large_shm.xml"


class FakeCar:
    def __init__(self, root: str | Path, topics: list[str], rate_bps: float = 2e6, fast: bool = True):
        self.root = Path(root)
        self.ws = self.root / "ws"
        self.rec = self.ws / "recordings"
        self.rec.mkdir(parents=True, exist_ok=True)
        prof = self.ws / PROFILE_REL
        prof.parent.mkdir(parents=True, exist_ok=True)
        prof.write_text("<profiles/>\n")
        self.tmp = self.root / "tmp"
        self.tmp.mkdir(exist_ok=True)
        self.state = self.root / "state"
        self.rate_file = self.root / "rate"
        self.set_rate(rate_bps)
        self.env = {"FAKE_WS": str(self.ws), "FAKE_TMP": str(self.tmp), "FAKE_TOPICS": " ".join(topics),
                    "FAKE_RATE_FILE": str(self.rate_file), "FAKE_CONTAINER": CONTAINER}
        self.global_args = ["--state", str(self.state), "--rec-root-host", str(self.rec),
                            "--docker", str(FAKE_BIN / "docker")]
        if fast:
            self.global_args += ["--watch-period-s", "0.5", "--stop-grace-s", "10", "--start-wait-s", "8"]

    def set_rate(self, bps: float) -> None:
        self.rate_file.write_text(str(bps))

    def ctl(self):
        from robot.mapping.bag import LocalBagCtl
        return LocalBagCtl(self.global_args, self.env)

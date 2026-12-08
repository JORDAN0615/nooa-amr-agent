"""偵測模型版的「看到東西就走過去」：假 Perceptor + 假偵測服務（照劇本回答框），不用 GPU、不用 LLM。

重現 2026-11-27 Grounding DINO 在真車照片上的錯：分數最高的是「floor」整片地板、手臂上的白色圓筒，
真正的水壺分數反而較低。篩選規則和深度要把錯的刷掉。

執行：uv run python -m robot.test.test_object_detector
"""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from robot.backend import RobotError
from robot.fake_rosbridge import serve
from robot.object_nav import DetectorLocator, go_to_object, parse_query
from robot.ros2_backend import Ros2Backend

PORT, DPORT = 9196, 9197
URL = f"ws://127.0.0.1:{PORT}"
DURL = f"http://127.0.0.1:{DPORT}"

FLOOR = {"box": [0, 200, 640, 360], "score": 0.56, "label": "floor"}
ARM = {"box": [40, 0, 90, 40], "score": 0.44, "label": "water bottle"}        # 畫面頂端：離地 1 m 以上
BOTTLE = {"box": [300, 190, 330, 240], "score": 0.30, "label": "water bottle"}
BOTTLE2 = {"box": [420, 200, 445, 245], "score": 0.27, "label": "bottle"}


class Detector:
    boxes: list = []
    queries: list = []


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Detector.queries.append(req["query"])
        body = json.dumps({"boxes": Detector.boxes, "width": 640, "height": 360, "ms": 5}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class ScriptedPicker(DetectorLocator):
    """VLM 挑選換成照劇本：記下它看到幾個候選，回答第 answer 個（從 0 起算，None = 都不是）。"""

    def __init__(self, url, answer):
        super().__init__(url, llm=None)
        self.answer, self.seen = answer, None

    async def pick(self, image_path, request, cands, timeout):
        self.seen = cands
        self.last["pick"] = {"index": self.answer, "reason": "script"}
        return self.answer


async def expect_error(coro, contains):
    try:
        await coro
    except RobotError as e:
        assert contains in str(e), e
        return
    raise AssertionError(f"expected RobotError containing {contains!r}")


async def main():
    srv = HTTPServer(("127.0.0.1", DPORT), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    fake, server, task = await serve(PORT)
    fake.x, fake.y, fake.yaw = 1.0, -0.3, 30.0
    fake.set_reported(*fake.true_pose())
    log = lambda *a: None
    goals = lambda: [m for t, m in fake.received if t == "/goal_pose"]
    try:
        # 0. 查詢拆解：位置詞不能給 DINO（會把地板框出來）
        q = await parse_query("water bottle on the floor", None)
        assert q.noun == "water bottle" and q.on_floor, q
        q = await parse_query("red box", None)
        assert q.noun == "red box" and not q.on_floor, q
        await expect_error(parse_query("地上的水壺", None), "in English")
        print("  ✅ 「water bottle on the floor」→ 給偵測模型的是「water bottle」，另外記住「要在地上」")

        async with Ros2Backend(url=URL) as be:
            be.cfg["object_nav"]["image_dir"] = "runs/test_object_images"
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(1.5)

            # 1. 今天的情況：地板、手臂上的圓筒分數都比水壺高 → 都被刷掉，選到水壺，不用問 VLM
            Detector.boxes, Detector.queries = [FLOOR, ARM, BOTTLE], []
            loc = ScriptedPicker(DURL, answer=1)
            fix = await go_to_object(be, loc, "water bottle on the floor", go=False, log=log)
            assert fix.bbox == tuple(BOTTLE["box"]), fix.bbox
            assert set(Detector.queries) == {"water bottle"}, Detector.queries      # 三顆相機各問一次，都只給名詞
            assert loc.seen is None, "only one candidate left: the VLM must not be asked"
            why = {r["label"] + str(r["score"]): r["why"] for r in loc.last["rejected"]}
            assert "not the object" in why["floor0.56"] and "above the floor" in why["water bottle0.44"], why
            assert fix.image.with_suffix(".json").exists()
            rec = json.loads(fix.image.with_suffix(".json").read_text())
            assert rec["detector"]["rejected"] and rec["error"] is None, rec
            print("  ✅ 地板（標籤不對）、手臂圓筒（離地 1 m 以上）被刷掉 → 選到分數較低的真水壺，不用問 VLM")

            # 2. 沒說「地上的」→ 手臂圓筒也算候選 → 兩個以上才請 VLM 挑；VLM 挑第 2 個就用第 2 個
            Detector.boxes = [ARM, BOTTLE]
            loc = ScriptedPicker(DURL, answer=1)
            fix = await go_to_object(be, loc, "water bottle", go=False, log=log)
            assert loc.seen is not None and len(loc.seen) == 2 and fix.bbox == tuple(BOTTLE["box"]), fix.bbox
            assert all("distance_m" in c and "height_m" in c for c in loc.seen), loc.seen
            print("  ✅ 剩兩個候選 → 請 VLM 挑（附距離、離地高度）→ 用它挑的那個")

            # 3. VLM 說都不是 → 不走
            Detector.boxes = [BOTTLE, BOTTLE2]
            await expect_error(go_to_object(be, ScriptedPicker(DURL, answer=None), "blue water bottle", log=log),
                               "None of the 2")
            print("  ✅ VLM 說候選都不是 → 不送目標")

            # 4. 全部不合理 → 說清楚為什麼、不走
            Detector.boxes = [FLOOR, ARM]
            await expect_error(go_to_object(be, ScriptedPicker(DURL, 0), "water bottle on the floor", log=log),
                               "Cannot find")
            Detector.boxes = []
            await expect_error(go_to_object(be, ScriptedPicker(DURL, 0), "water bottle", log=log), "nothing detected")
            print("  ✅ 只有地板和手臂圓筒、或什麼都沒偵測到 → 回報看不到，不送目標")

            # 5. 偵測服務連不到 → 清楚的錯誤，不走
            await expect_error(go_to_object(be, ScriptedPicker("http://127.0.0.1:9", 0), "water bottle", log=log),
                               "did not answer")
            print("  ✅ 偵測服務連不到 → 清楚的錯誤，不送目標")

            # 6. 走過去：選到的水壺 → 送一個目標
            Detector.boxes = [FLOOR, ARM, BOTTLE]
            fix = await go_to_object(be, ScriptedPicker(DURL, 0), "water bottle on the floor", go=True, log=log)
            assert len(goals()) == 1
            print(f"  ✅ 走過去：停在 ({fake.x:.2f}, {fake.y:.2f})，水壺前 0.6 m")
        print("全部通過")
    finally:
        task.cancel()
        server.close()
        srv.shutdown()


asyncio.run(main())

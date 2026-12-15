"""三顆相機找東西（2026-12-08）：三顆都拍、都偵測（一顆一顆拍），前方優先；用找到那顆相機的深度和安裝位置算位置。

假 Perceptor 發三顆 ZED 的彩色、深度（都是 2 m）、CameraInfo。左右相機的 /tf_static 先不發（真車經 rosbridge 收不到，
用 perceptor.yaml 的備用安裝位置），最後再發，確認兩種算法一樣。
假偵測服務看收到的是哪一張圖，只在「有水壺」的那張回框。不用 LLM、不用真車。
1. 只有左相機看得到 → 用左相機：物體在車子左邊約 2.2 m，停車點面向左邊；結果和網頁事件都說是 left
2. 前方看得到 → 用前方（左邊分數更高也一樣）；左右也偵測過，結果存 JSON
3. 都看不到 → 錯誤說三顆各自為什麼沒有，不送目標
4. 左右都看得到 → 用偵測分數高的那顆
5. go=True：開到左邊那個水壺前面
6. 預設相機不是三顆之一（Orbbec）→ 只看那一顆，不找左右
7. 左右相機的 /tf_static 收得到時，算出的位置跟備用安裝位置一樣
8. 網頁不用等 VLM 審核：審核開始前就先收到 DINO 的候選框（pending，還沒選），選定後再收到正式結果；
   審核最多等 20 s（2026-12-15 Jordan 從 40 降到 20）

執行：uv run python -m robot.test.test_object_cameras
"""
import asyncio
import base64
import io
import json
import math
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

from PIL import Image as PImage

from robot import object_nav
from robot.backend import RobotError
from robot.fake_rosbridge import serve
from robot.object_nav import DetectorLocator, go_to_object
from robot.ros2_backend import Ros2Backend, select_camera

PORT, DPORT = 9248, 9249
URL = f"ws://127.0.0.1:{PORT}"
X0, Y0, H0 = 1.0, -0.3, 30.0


def jpeg(rgb) -> bytes:
    b = io.BytesIO()
    PImage.new("RGB", (640, 360), rgb).save(b, "JPEG")
    return b.getvalue()


FRONT, LEFT, RIGHT = jpeg((120, 120, 120)), jpeg((200, 40, 40)), jpeg((40, 40, 200))
BOX = [297, 160, 338, 200]                         # 畫面中央（深度相機 cx 317.5、cy 180.25）


class Det:
    boxes: dict[bytes, list] = {}                  # 哪張圖 → 框
    seen: list[str] = []                           # 收到的圖（front / left / right）


NAMES = {FRONT: "front", LEFT: "left", RIGHT: "right"}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        img = base64.b64decode(json.loads(self.rfile.read(int(self.headers["Content-Length"])))["image_b64"])
        Det.seen.append(NAMES.get(img, "?"))
        body = json.dumps({"boxes": Det.boxes.get(img, []), "width": 640, "height": 360, "ms": 5}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def bottle(score=0.5):
    return [{"box": BOX, "score": score, "label": "water bottle"}]


def goals(fake):
    return [m for t, m in fake.received if t == "/goal_pose"]


async def main():
    srv = HTTPServer(("127.0.0.1", DPORT), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    fake, server, task = await serve(PORT)
    fake.x, fake.y, fake.yaw = X0, Y0, H0
    fake.set_reported(*fake.true_pose())
    fake.image_jpeg, fake.side_jpeg = FRONT, {"left": LEFT, "right": RIGHT}
    fake.side_static_tf = False                    # 跟真車一樣：rosbridge 只轉第一則 latched /tf_static
    events = []
    object_nav.OBSERVERS.append(events.append)
    log = lambda *a: None
    try:
        async with Ros2Backend(url=URL) as be:
            be.cfg["object_nav"]["image_dir"] = "runs/test_object_cameras"
            be.cfg["object_nav"]["parking"] = {"enabled": False}
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(1.5)
            loc = DetectorLocator(f"http://127.0.0.1:{DPORT}", llm=None)
            assert be.cfg["camera"]["profile"] == "zed_front", be.cfg["camera"]
            assert be.static_transform("base_link", "zed_46097869_left_camera_frame_optical") is None

            # 1. 只有左相機看得到
            Det.boxes, Det.seen = {LEFT: bottle()}, []
            fix = await go_to_object(be, loc, "water bottle", go=False, log=log)
            fwd, left, up = fix.object_base
            assert fix.camera == "left", fix
            assert abs(fwd + 0.06) < 0.02 and abs(left - 2.20) < 0.02 and abs(up - 0.05) < 0.03, fix.object_base
            ex = X0 + math.cos(math.radians(H0)) * fwd - math.sin(math.radians(H0)) * left
            ey = Y0 + math.sin(math.radians(H0)) * fwd + math.cos(math.radians(H0)) * left
            assert math.dist(fix.object_map, (ex, ey)) < 0.05, (fix.object_map, (ex, ey))
            assert abs((fix.goal.yaw_deg - (H0 + 90) + 180) % 360 - 180) < 3, fix.goal   # 停車點面向左邊
            assert Det.seen[0] == "front" and sorted(Det.seen) == ["front", "left", "right"], Det.seen  # 每顆只偵測一次
            assert fake.max_depth_subs == 1, fake.max_depth_subs                          # 一顆一顆拍（同時拍會擠住 TF）
            assert events[-1]["camera"] == "left" and events[-1]["error"] is None, events[-1]
            assert not goals(fake)
            print("  ✅ 只有左相機看得到 → 用左相機的深度和安裝位置（perceptor.yaml 備用值）：物體在左邊 2.20 m，"
                  "停車點面向左；網頁事件標 left")
            side_fix = fix

            # 2. 前方看得到 → 不拍左右
            Det.boxes, Det.seen = {FRONT: bottle(), LEFT: bottle(0.9)}, []
            fix = await go_to_object(be, loc, "water bottle", go=False, log=log)
            assert fix.camera == "front" and sorted(Det.seen) == ["front", "left", "right"], (fix.camera, Det.seen)
            assert abs(fix.object_base[1]) < 0.1 and fix.object_base[0] > 2, fix.object_base
            assert events[-1]["camera"] == "front" and [c["score"] for c in events[-1]["candidates"]] == [0.5]
            left_json = sorted(fix.image.parent.glob("*_left_color.json"))[-1]
            assert "not used: the front camera" in json.loads(left_json.read_text())["error"], left_json
            print("  ✅ 前方看得到 → 用前方（左邊分數更高也一樣）；三顆都偵測過，左邊的結果存 JSON、註明沒用到")

            # 3. 都看不到
            Det.boxes, Det.seen = {}, []
            try:
                await go_to_object(be, loc, "water bottle", go=True, log=log)
                raise AssertionError("三顆都沒有，應該報錯")
            except RobotError as e:
                msg = str(e)
            assert all(f"{n}:" in msg for n in ("front", "left", "right")) and "front, left or right" in msg, msg
            assert not goals(fake) and sorted(Det.seen) == ["front", "left", "right"], Det.seen
            assert events[-1]["error"] == msg and events[-1]["camera"] == "front", events[-1]
            print("  ✅ 三顆都看不到 → 錯誤說每一顆為什麼沒有；不送目標")

            # 4. 左右都看得到 → 分數高的（右邊後找，但用左邊；網頁的候選框也要是左邊那張的）
            Det.boxes = {LEFT: bottle(0.7), RIGHT: bottle(0.4)}
            fix = await go_to_object(be, loc, "water bottle", go=False, log=log)
            assert fix.camera == "left" and fix.object_base[1] > 2, (fix.camera, fix.object_base)
            ev = events[-1]
            assert ev["camera"] == "left" and [c["score"] for c in ev["candidates"]] == [0.7], ev
            assert ev["image"] == str(fix.image) and "_left" in Path(ev["image"]).name, ev["image"]
            right_json = sorted(fix.image.parent.glob("*_right_color.json"))[-1]
            assert "not used: the left camera" in json.loads(right_json.read_text())["error"], right_json
            Det.boxes = {LEFT: bottle(0.4), RIGHT: bottle(0.7)}
            fix = await go_to_object(be, loc, "water bottle", go=False, log=log)
            assert fix.camera == "right" and fix.object_base[1] < -2, (fix.camera, fix.object_base)
            print("  ✅ 左右都看得到 → 用偵測分數高的那顆；網頁顯示的照片和候選框是那顆的")

            # 5. 真的開過去（左邊）
            Det.boxes = {LEFT: bottle()}
            n = len(goals(fake))
            fix = await go_to_object(be, loc, "water bottle", go=True, log=log)
            assert len(goals(fake)) == n + 1 and fix.camera == "left", goals(fake)
            assert math.dist((fake.x, fake.y), (fix.goal.x, fix.goal.y)) < 0.1, ((fake.x, fake.y), fix.goal)
            print("  ✅ go=True：開到左邊那個水壺前面")

            # 6. 預設相機是 Orbbec → 只看那一顆
            fake.x, fake.y, fake.yaw = X0, Y0, H0
            fake.set_reported(*fake.true_pose())
            await asyncio.sleep(0.5)
            select_camera(be.cfg, "orbbec_front")
            Det.boxes, Det.seen = {LEFT: bottle()}, []
            try:
                await go_to_object(be, loc, "water bottle", go=False, log=log)
                raise AssertionError("Orbbec 看不到，應該報錯")
            except RobotError as e:
                assert "front camera" in str(e) and "left" not in Det.seen, (e, Det.seen)
            print("  ✅ 預設相機不是三顆之一（Orbbec）→ 只看那一顆，不找左右")

            # 7. 收得到左右相機的 /tf_static → 用 TF，結果跟備用值一樣（備用值的朝向沒寫錯）
            select_camera(be.cfg, "zed_front")
            fake.x, fake.y, fake.yaw = X0, Y0, H0
            fake.set_reported(*fake.true_pose())
            fake.side_static_tf = True
            await asyncio.sleep(1.0)
            assert be.static_transform("base_link", "zed_46097869_left_camera_frame_optical") is not None
            Det.boxes = {LEFT: bottle()}
            fix = await go_to_object(be, loc, "water bottle", go=False, log=log)
            assert fix.camera == "left" and math.dist(fix.object_base, side_fix.object_base) < 0.005, \
                (fix.object_base, side_fix.object_base)
            print("  ✅ 收得到左右相機的 /tf_static 時用 TF，位置跟 perceptor.yaml 備用值算的一樣")

            # 8. 審核很慢時網頁先看到候選框
            class SlowReview(DetectorLocator):
                seen_at_review: list = []

                async def review(self, image_path, request, cands, timeout):
                    self.seen_at_review.append((dict(events[-1]), timeout))   # 審核開始時網頁已經收到什麼
                    await asyncio.sleep(0.3)
                    self.last["review"] = {"verified": None, "note": "slow reviewer (test)"}
                    return 0
            slow = SlowReview(f"http://127.0.0.1:{DPORT}", llm=None)
            Det.boxes = {FRONT: bottle(0.6)}
            n = len(events)
            fix = await go_to_object(be, slow, "water bottle", go=False, log=log)
            (early, timeout), = slow.seen_at_review
            assert early["pending"] is True and early["chosen"] is None and early["error"] is None, early
            assert [c["score"] for c in early["candidates"]] == [0.6] and early["image"] == str(fix.image), early
            assert timeout == 20 and object_nav.DEFAULTS["detector"]["pick_timeout_s"] == 20, timeout
            final = events[-1]
            assert len(events) == n + 2 and final["pending"] is False and final["chosen"] == list(fix.bbox), final
            print("  ✅ 審核開始前網頁就收到 DINO 候選框（審核中），選定後再收到正式結果；審核最多等 20 s")
    finally:
        object_nav.OBSERVERS.remove(events.append)
        task.cancel()
        server.close()
        srv.shutdown()
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())

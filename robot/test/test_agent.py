"""操作員 agent 的測試：假 Perceptor + 假偵測服務 + 照劇本回答的規劃器（不用 LLM、不用真車）。

執行：uv run python -m robot.test.test_agent
"""
import asyncio
import json
import math
import threading
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

from robot.agent import OperatorAction, RobotAgent, RobotSkills
from robot.backend import RobotError
from robot.fake_rosbridge import serve
from robot.object_nav import DetectorLocator
from robot.ros2_backend import Ros2Backend

PORT, DPORT = 9198, 9199
URL = f"ws://127.0.0.1:{PORT}"
PLACES = {"home": {"x": 0.0, "y": 0.0, "yaw": 0, "desc": "home / 起點"},
          "shelf_a": {"x": 4.0, "y": 1.5, "yaw": 90, "desc": "shelf A / A 貨架"},
          "far": {"x": 16.0, "y": 0.0, "yaw": 0, "desc": "far corner (path is blocked in the fake)"}}
BOTTLE = {"box": [300, 190, 330, 240], "score": 0.5, "label": "water bottle"}


class Det:
    boxes = [BOTTLE]


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps({"boxes": Det.boxes, "width": 640, "height": 360, "ms": 5}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class Script:
    """照劇本回答；記下每一輪看到的狀況。"""

    def __init__(self, *actions, fail=False):
        self.actions, self.seen, self.fail = list(actions), [], fail

    async def next_action(self, obs, rules=""):
        self.seen.append(obs)
        self.rules = rules
        if self.fail:
            raise RuntimeError("model endpoint down")
        return self.actions.pop(0) if self.actions else A("finish", message="script ended")


def A(skill, **kw):
    return OperatorAction(skill=skill, reason=kw.pop("reason", "test"), **kw)


async def expect_robot_error(coro, contains):
    try:
        await coro
    except RobotError as e:
        assert contains in str(e), e
        return
    raise AssertionError(f"expected RobotError containing {contains!r}")


def goals(fake):
    return [(m["pose"]["position"]["x"], m["pose"]["position"]["y"]) for t, m in fake.received if t == "/goal_pose"]


async def main():
    srv = HTTPServer(("127.0.0.1", DPORT), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    fake, server, task = await serve(PORT)
    log = lambda *a: None
    try:
        async with Ros2Backend(url=URL) as be:
            be.places = be.cfg["places"] = PLACES
            be.cfg["bounds"] = {"x_min": -5.0, "x_max": 20.0, "y_min": -10.0, "y_max": 10.0}
            be.cfg["object_nav"]["image_dir"] = "runs/test_object_images"
            be.cfg["agent_image_dir"] = "runs/test_agent/img"      # look 的照片不寫進真的 runs/agent_images
            be.cfg["nav_aborted_retry_wait_s"] = 0.05              # 加速 ABORTED 重試測試
            await be.start_cuvslam()
            await be.start_nvblox()
            await asyncio.sleep(1.5)
            skills = RobotSkills(be, llm=None, locator=DetectorLocator(f"http://127.0.0.1:{DPORT}"), log=log)
            cfg = {"log_dir": "runs/test_agent"}

            # 1. 兩段指令：去地點 → 去物體 → finish；agent 看得到地點表、每一步的結果
            fake.x, fake.y, fake.yaw = 0.0, 0.0, 0.0
            fake.set_reported(*fake.true_pose())
            p = Script(A("go_to_place", place="shelf_a"), A("go_to_object", object="water bottle"),
                       A("finish", message="到了水壺前面"))
            ag = RobotAgent(skills, p, cfg, log)
            r = await ag.handle("先去 A 貨架，再走到水壺前面")
            assert r.status == "done" and [s.skill for s in r.steps] == ["go_to_place", "go_to_object", "finish"], r
            assert all(s.ok for s in r.steps) and len(goals(fake)) == 2, (r.steps, goals(fake))
            assert set(p.seen[0].places) == set(PLACES) and p.seen[1].history[0].result == "arrived at shelf_a"
            assert math.dist((r.final["x"], r.final["y"]), goals(fake)[-1]) < 0.06, (r.final, goals(fake))
            print("  ✅ 「先去 A 貨架，再走到水壺前面」→ go_to_place → go_to_object → finish；回報用真實位置")

            # 2. 連續對話：下一句看得到上一句做了什麼、在哪裡結束 → 「回剛剛那裡」可以用 go_to_pose
            prev = ag.turns[-1].ended_at
            p.actions = [A("go_to_place", place="home"),
                         A("go_to_pose", x=prev["x"], y=prev["y"], yaw_deg=prev["yaw_deg"]), A("finish", message="ok")]
            p.seen.clear()
            await ag.handle("回 home")
            r = await ag.handle("再回剛剛水壺那裡")
            assert p.seen[-1].earlier_turns[0].request == "先去 A 貨架，再走到水壺前面", p.seen[-1].earlier_turns
            assert r.status == "done" and math.dist((r.final["x"], r.final["y"]), (prev["x"], prev["y"])) < 0.06, r
            print("  ✅ 連續對話：agent 記得前面說過的話和結束位置 →「再回剛剛那裡」回得去")

            # 2b. 「走回來」：開始位置由程式記下、給 agent；行為規則（AGENT.md）每句話都交給它
            start = (fake.x, fake.y)

            class ComeBack(Script):                      # 第 2 步照抄 agent 看到的 request_start
                async def next_action(self, obs, rules=""):
                    if len(self.seen) == 1:
                        rs = obs.request_start
                        self.actions = [A("go_to_pose", x=rs["x"], y=rs["y"], yaw_deg=rs["yaw_deg"]),
                                        A("finish", message="回來了")]
                    return await super().next_action(obs, rules)
            p = ComeBack(A("go_to_place", place="shelf_a"))
            r = await RobotAgent(skills, p, cfg, log).handle("去 A 貨架再走回來")
            assert "Positions you can return to" in p.rules, "AGENT.md must be passed to the planner"
            assert math.dist((p.seen[0].request_start["x"], p.seen[0].request_start["y"]), start) < 0.06
            assert r.status == "done" and math.dist((r.final["x"], r.final["y"]), start) < 0.06, (r, start)
            assert all(s.decide_s is not None for s in r.steps), r.steps
            print("  ✅「去 A 貨架再走回來」→ agent 拿到這句話開始的位置 → 回到原處；AGENT.md 有交給模型；每步記決策時間")

            # 2c. look：左、前、右三顆一起拍，拼成一張 → 只附在下一步給規劃模型自己看；不會動
            from PIL import Image as PImage
            import io
            class Seeing(Script):
                async def next_action(self, obs, rules="", images=None):
                    self.images = getattr(self, "images", []) + [list(images or [])]
                    return await super().next_action(obs, rules)
            n_goals = len(goals(fake))
            bad_jpeg, fake.image_jpeg = fake.image_jpeg, (Path(__file__).parent / "data" / "front_view.jpg").read_bytes()
            def solid(rgb):
                b = io.BytesIO()
                PImage.new("RGB", (640, 400), rgb).save(b, "JPEG")
                return b.getvalue()
            fake.side_jpeg = {"left": solid((255, 0, 0)), "right": solid((0, 0, 255))}
            p = Seeing(A("look"), A("where_am_i"), A("finish", message="前面有一個水壺"))
            r = await RobotAgent(skills, p, cfg, log).handle("前面有什麼？不要動")
            assert [s.skill for s in r.steps] == ["look", "where_am_i", "finish"] and r.status == "done", r.steps
            assert [len(i) for i in p.images] == [0, 1, 0], p.images        # 只有 look 之後那一步有照片
            assert "attached to your next step" in r.steps[0].result and "LEFT | FRONT | RIGHT" in r.steps[0].result
            with PImage.open(p.images[1][0]) as im:
                im = im.convert("RGB")
                assert im.width > 4 * im.height, im.size                     # 三格並排
                lx, rx, y = im.width // 8, im.width * 7 // 8, im.height * 2 // 3
                assert im.getpixel((lx, y))[0] > 200 and im.getpixel((rx, y))[2] > 200, \
                    (im.getpixel((lx, y)), im.getpixel((rx, y)))             # 左格是左相機、右格是右相機
            assert len(goals(fake)) == n_goals
            print("  ✅ look → 左、前、右三顆拼成一張（左格＝左相機、右格＝右相機），只附在下一步；車子沒動")

            p = Seeing(A("look", camera="left"), A("finish", message="左邊是紅色的牆"))
            r = await RobotAgent(skills, p, cfg, log).handle("左邊有什麼？")
            assert p.images[1][0].read_bytes() == fake.side_jpeg["left"] and "the left camera" in r.steps[0].result
            p = Seeing(A("look", camera="back"), A("finish", message="x"))
            r = await RobotAgent(skills, p, cfg, log).handle("後面有什麼？")
            assert not r.steps[0].ok and "camera must be one of" in r.steps[0].result, r.steps[0]
            print("  ✅ look camera=left 只拍左相機（原圖附給模型）；不存在的相機（back）先擋下")

            fake.side_jpeg["right"] = b""                # 右相機沒畫面：照樣看得到其他兩顆，並說明右邊沒有
            p = Seeing(A("look"), A("finish", message="x"))
            r = await RobotAgent(skills, p, cfg, log, ).handle("周圍有什麼？")
            assert r.steps[0].ok and "no photo from right" in r.steps[0].result and len(p.images[1]) == 1, r.steps[0]
            print("  ✅ 有一顆沒畫面 → 照樣附另外兩顆，結果裡說哪一顆沒有")
            fake.side_jpeg = {"left": None, "right": None}

            fake.image_jpeg = bad_jpeg                   # 壞掉的照片：look 回報錯誤給 agent，不附給模型
            p = Seeing(A("look"), A("finish", message="相機照片壞了"))
            r = await RobotAgent(skills, p, cfg, log).handle("前面有什麼？")
            assert not r.steps[0].ok and "could not be read" in r.steps[0].result and p.images == [[], []], r.steps
            print("  ✅ 照片讀不了 → look 回報錯誤給 agent，不附給模型（模型伺服器不會整個拒絕）")

            # 2c. 編出來的座標不准開；操作員親口說的數字可以
            n = len(goals(fake))
            p = Script(A("go_to_pose", x=1.234, y=-0.777, yaw_deg=0), A("finish", message="x"))
            r = await RobotAgent(skills, p, cfg, log).handle("走回來")
            assert "not a recorded position" in r.steps[0].result and len(goals(fake)) == n, r.steps[0]
            p = Script(A("go_to_pose", x=2.5, y=-1.0, yaw_deg=0), A("finish", message="ok"))
            r = await RobotAgent(skills, p, cfg, log).handle("去 x=2.5 y=-1.0")
            assert r.steps[0].ok and len(goals(fake)) == n + 1, r.steps[0]
            print("  ✅ go_to_pose：模型編的座標執行前擋下；操作員說的數字或記錄過的位置才准開")

            # 3. 不合格的決定：不存在的地點 → 執行前擋下、告訴 agent 原因 → 它改正
            n = len(goals(fake))
            p = Script(A("go_to_place", place="kitchen"), A("ask_operator", message="沒有廚房這個地點，要去哪？"))
            r = await RobotAgent(skills, p, cfg, log).handle("去廚房")
            assert r.status == "asked" and "unknown place" in p.seen[1].history[0].result, p.seen[1].history
            assert len(goals(fake)) == n
            print("  ✅ 不存在的地點 → 執行前擋下並告訴 agent → agent 改成問人；沒送目標")

            # 4. 技能失敗（路被擋）→ 錯誤訊息給 agent；同一個失敗動作最多再試一次，第三次被擋
            p = Script(*[A("go_to_place", place="far")] * 3, A("finish", message="路被擋住了"))
            r = await RobotAgent(skills, p, cfg, log).handle("去最遠的角落")
            res = [s.result for s in r.steps]
            assert not r.steps[0].ok and "ABORTED" in res[0], res
            assert "already failed 2 times" in res[2] and r.status == "done", res
            print("  ✅ 路被擋 → agent 收到錯誤；同一個失敗動作最多重試一次，之後執行前就擋下")

            # 4b. 僅在 Nav2 ABORTED 且定位正常時冷靜等待重試；逾時／取消／定位不健康不進入等待重試
            calls = []

            async def flaky_aborted():
                calls.append("aborted")
                if len(calls) == 1:
                    raise RobotError("Navigation to shelf_a ended with ABORTED. The path may be blocked.")

            res_retry = await skills.drive(flaky_aborted, "shelf_a")
            assert len(calls) == 2 and "ABORTED retry" in res_retry, (calls, res_retry)

            timeout_calls = []

            async def always_timeout():
                timeout_calls.append("timeout")
                raise RobotError("Navigation to shelf_a took longer than 50 s; goal cancelled.")

            try:
                await skills.drive(always_timeout, "shelf_a")
                raise AssertionError("expected timeout RobotError")
            except RobotError as e:
                assert "took longer than" in str(e), e
            assert len(timeout_calls) == 1, f"timeout must not retry: {timeout_calls}"
            print("  ✅ 僅在 ABORTED 且定位正常時等待重試；逾時／非 ABORTED 不受影響直接回報")

            # 5. 模型掛掉 → 停下來，不亂動
            n = len(goals(fake))
            r = await RobotAgent(skills, Script(fail=True), cfg, log).handle("去 A 貨架")
            assert r.status == "stopped" and "planner model failed" in r.message and len(goals(fake)) == n, r
            print("  ✅ 規劃模型掛掉 → 停下來回報，不送任何目標")

            # 6. 步數上限 → 停
            p = Script(*[A("where_am_i")] * 10)
            r = await RobotAgent(skills, p, {**cfg, "max_steps": 3}, log).handle("你在哪")
            assert r.status == "stopped" and len(r.steps) == 3, r
            print("  ✅ 用完步數 → 停下來，不會無限繞圈")

            # 7. 只看不走：look_for 回報位置、不送目標；dry-run 的 go_to_object 也不送
            n = len(goals(fake))
            p = Script(A("look_for", object="water bottle"), A("go_to_object", object="water bottle"),
                       A("finish", message="ok"))
            dry = RobotSkills(be, llm=None, locator=DetectorLocator(f"http://127.0.0.1:{DPORT}"), dry_run=True, log=log)
            r = await RobotAgent(dry, p, cfg, log).handle("看看水壺在哪，然後假裝走過去")
            assert "found 'water bottle'" in r.steps[0].result and "[dry-run]" in r.steps[1].result, r.steps
            assert len(goals(fake)) == n
            print("  ✅ look_for 只回報位置；dry-run 的 go_to_object 只算停車點 → 都不送目標")

            # 7b. dry-run 的 go_to_place / go_to_pose 也要真的檢查（車身放得下、Nav2 算得出路），不送目標
            fake.obstacles.append((4.3, 1.0, 4.6, 2.0))          # shelf_a 朝 90° 時車身右側（+x）壓到
            fake.unreachable.append((7.5, 2.5, 8.5, 3.5))        # 空的但規劃不到
            try:
                ok = await dry.call("go_to_place", {"place": "home"})
                assert "[dry-run]" in ok and "robot fits" in ok and "Nav2 can plan" in ok, ok
                await expect_robot_error(dry.call("go_to_place", {"place": "shelf_a"}), "would not fit")
                await expect_robot_error(dry.call("go_to_pose", {"x": 8.0, "y": 3.0, "yaw_deg": 0}), "cannot plan")
                assert len(goals(fake)) == n
            finally:
                fake.obstacles.pop()
                fake.unreachable.pop()
            print("  ✅ dry-run 的 go_to_place / go_to_pose：車身碰到障礙、Nav2 算不出路 → 報錯；都不送目標")

            # 7c. 原地轉向用 turn（Nav2 spin，不規劃路線；靠桌子、紙箱時 go_to_pose 會算不出路）
            assert "[dry-run] would turn +90°" in await dry.call("turn", {"angle_deg": 90})
            fake.spins.clear()
            out = await skills.call("turn", {"angle_deg": 120})
            assert fake.spins == [60.0, 60.0] and "turned +120°" in out, (fake.spins, out)
            assert len(goals(fake)) == n
            print("  ✅ turn：原地轉 120° → Nav2 spin 分兩次 60°，不送導航目標；dry-run 不轉")

            # 8. 定位壞掉時：技能直接回報錯誤（這個測試沒接修復 agent），agent 收到「要人重新定位」
            fake.health = {"reason": "unlocalized", "tilt": 0.4, "localized": "True"}   # jump 現在先只靠輪子（test_wheel_only）
            await asyncio.sleep(1.2)
            n = len(goals(fake))
            p = Script(A("go_to_place", place="home"), A("ask_operator", message="定位壞了，請幫忙重新定位"))
            r = await RobotAgent(skills, p, cfg, log).handle("回 home")
            assert not r.steps[0].ok and "re-localize" in r.steps[0].result and r.status == "asked", r.steps
            assert len(goals(fake)) == n and r.final["localization_ok"] is False
            fake.health = {"reason": "ok", "tilt": 0.4, "localized": "True"}
            print("  ✅ 定位不健康 → 技能拒絕出發、錯誤訊息給 agent → agent 改成請人處理")

            # 10. relocalize 技能：操作員說「重新定位」→ 修復 agent 修好 → 回報新位置
            from robot.localization import LocalizationService, RelocalizationPolicy
            from robot.recovery_agent import RecoveryAction
            rc = be.cfg["relocalization"]
            rc.update(verify_watch_s=1, vgl_timeout_s=1.5, max_auto_per_window=0)   # 每小時額度「已用完」
            rc["scan"].update(settle_s=0.3, vgl_timeout_s=1.5)
            rc["agent"].update(image_dir="runs/test_recovery_images", time_budget_s=60)
            svc = LocalizationService(be)
            await svc.start()
            policy = RelocalizationPolicy(rc)
            fake.vgl_delay_s = 0.3

            class Rec:                                     # 修復 agent 的決策者：照劇本（這裡直接交給人）
                calls = 0

                async def decide(self, obs, image_path):
                    Rec.calls += 1
                    return RecoveryAction(skill="ask_human", reason="test: nothing distinctive in view")

            rskills = RobotSkills(be, llm=None, svc=svc, policy=policy, log=log, recovery_decider=Rec(),
                                  locator=DetectorLocator(f"http://127.0.0.1:{DPORT}"))
            fake.vgl_match_if = lambda f: True
            fake.health = {"reason": "unlocalized", "tilt": 0.4, "localized": "True"}   # jump 現在先只靠輪子（test_wheel_only）
            await asyncio.sleep(1.2)
            assert not be.localization_health()["ok"]
            p = Script(A("relocalize"), A("finish", message="已重新定位"))
            r = await RobotAgent(rskills, p, cfg, log).handle("重新定位")
            assert r.steps[0].skill == "relocalize" and r.steps[0].ok, r.steps[0]
            assert "re-localized at" in r.steps[0].result and r.final["localization_ok"], (r.steps[0], r.final)
            assert Rec.calls == 0, "fixed at step 0 (try again in place): the recovery model is not needed"
            print("  ✅「重新定位」→ relocalize 技能 → 修復 agent 原地重試就修好 → 回報新位置、定位健康"
                  "（每小時額度設成 0 也照修：agent 不用每小時額度）")

            # 10b. 每句話的上限：同一句話修過就不能再修；下一句話再要求就可以
            fake.health = {"reason": "unlocalized", "tilt": 0.4, "localized": "True"}   # jump 現在先只靠輪子（test_wheel_only）
            await asyncio.sleep(1.2)
            class BreakAgain(Script):                    # 第一次修好後定位又壞掉，再要求修一次
                async def next_action(self, obs, rules=""):
                    if len(self.seen) == 1:
                        fake.health = {"reason": "unlocalized", "tilt": 0.4, "localized": "True"}   # jump 現在先只靠輪子（test_wheel_only）
                        while be.localization_health()["ok"]:
                            await asyncio.sleep(0.1)
                    return await super().next_action(obs, rules)
            ag1 = RobotAgent(rskills, BreakAgain(A("relocalize"), A("relocalize"), A("finish", message="x")),
                             {**cfg, "max_recoveries_per_request": 1}, log)
            r = await ag1.handle("重新定位")
            assert r.steps[0].ok and "already tried 1 times" in r.steps[1].result, r.steps
            ag1.planner = Script(A("relocalize"), A("finish", message="ok"))
            r = await ag1.handle("再重新定位一次")
            assert r.steps[0].ok, r.steps[0]
            print("  ✅ 每句話最多修 N 次（這裡設 1）：同一句話第二次被擋；下一句話再要求就照修")

            # 11. 修不好 → 錯誤附試過什麼和候選位置；同一句話不准再試，agent 改成問人
            fake.vgl_match_if = lambda f: False
            fake.health = {"reason": "unlocalized", "tilt": 0.4, "localized": "True"}   # jump 現在先只靠輪子（test_wheel_only）
            await asyncio.sleep(1.2)
            p = Script(A("relocalize"), A("relocalize"), A("ask_operator", message="修不好，請幫忙"))
            r = await RobotAgent(rskills, p, cfg, log).handle("你迷路了，修一下")
            assert not r.steps[0].ok and "did not succeed" in r.steps[0].result and "Tried:" in r.steps[0].result, \
                r.steps[0]
            assert "already failed" in r.steps[1].result and r.status == "asked", r.steps
            assert Rec.calls == 0, f"Phase 2 deterministic FSM must not call LLM decider, got {Rec.calls}"
            print("  ✅ 修不好 → 回報試過什麼、候選位置；同一句話不准再修第二次 → agent 改成問人")
            # 修完的善後：cuVGL 可能還在背景找，等它停、恢復健康，再讓後面的測試跑
            fake.vgl_match_if = lambda f: True
            fake.health = {"reason": "ok", "tilt": 0.4, "localized": "True"}
            for _ in range(60):
                if be.localization_health()["ok"]:
                    break
                await asyncio.sleep(0.25)
            be.clear_unexpected_vgl()

            # 12. dry-run：不修、不動，只說會做什麼
            p = Script(A("relocalize"), A("finish", message="ok"))
            r = await RobotAgent(dry, p, cfg, log).handle("重新定位")
            assert "[dry-run] would re-localize" in r.steps[0].result, r.steps[0]
            print("  ✅ dry-run 的 relocalize 只說會做什麼，不動")

            # 13. 模型還在想時按停：馬上停（不用等到 decide_timeout_s 300 s），這一步不執行、不送導航目標
            class Hang:
                cancelled = False

                async def next_action(self, obs, rules=""):
                    try:
                        await asyncio.sleep(30)
                    except asyncio.CancelledError:
                        Hang.cancelled = True
                        raise
                    return A("go_to_place", place="shelf_a")
            n = len(goals(fake))
            ag = RobotAgent(skills, Hang(), cfg, log)
            t = asyncio.ensure_future(ag.handle("去 A 貨架"))
            await asyncio.sleep(0.5)
            t0 = time.monotonic()
            ag.request_stop()
            r = await t
            assert time.monotonic() - t0 < 1.0, time.monotonic() - t0
            assert r.status == "stopped" and "模型還在決定第 1 步" in r.message and r.steps == [], r
            assert Hang.cancelled and len(goals(fake)) == n, "模型的請求被取消，車子沒動"
            ag._stop.set()                                   # 上一步一做完就按了停：不再問模型
            assert await ag._decide(Hang().next_action(None), 5.0) is None
            print("  ✅ 模型還在想時按停：馬上停、請求取消、沒送導航目標（不用等 300 s）")

            # 14. 每個 tool_start 都要有 tool_end（網頁靠它收掉轉圈和 DINO 畫面；2026-12-10 按停後 DINO 留了 10 分鐘）
            #     開車途中按停、tool 程式出錯：都要送 tool_end（ok=False）再送 turn_end
            import math as _m
            to = max(PLACES, key=lambda k: _m.dist((fake.x, fake.y), (PLACES[k]["x"], PLACES[k]["y"])) if k != "far" else -1)
            ag = RobotAgent(skills, Script(A("go_to_place", place=to), A("finish", message="ok")), cfg, log)
            evs = []
            ag.on_event = evs.append
            t = asyncio.ensure_future(ag.handle(f"去 {to}"))
            while not any(e["type"] == "tool_start" for e in evs):
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.3)
            ag.request_stop()
            r = await t
            kinds = [e["type"] for e in evs if e["type"] in ("tool_start", "tool_end", "turn_end")]
            end = next(e for e in evs if e["type"] == "tool_end")
            assert r.status == "stopped" and kinds == ["tool_start", "tool_end", "turn_end"], (r.status, kinds)
            assert end["ok"] is False and end["result"] == "STOPPED by the operator" and end["tool"] == "go_to_place"

            async def boom(a):
                raise ValueError("bug")
            ag = RobotAgent(skills, Script(A("where_am_i"), A("finish", message="ok")), cfg, log)
            ag._run_stoppable = boom
            evs = []
            ag.on_event = evs.append
            r = await ag.handle("我在哪")
            kinds = [e["type"] for e in evs if e["type"] in ("tool_start", "tool_end", "turn_end")]
            end = next(e for e in evs if e["type"] == "tool_end")
            assert r.status == "stopped" and kinds == ["tool_start", "tool_end", "turn_end"], (r.status, kinds)
            assert end["ok"] is False and "INTERNAL ERROR" in end["result"], end
            print("  ✅ 開車途中按停、tool 程式出錯：照樣送 tool_end（網頁的 DINO 畫面、轉圈才收得掉）")

            # 9. 每句話一行 JSON 紀錄
            lines = [json.loads(l) for f in sorted(__import__("pathlib").Path("runs/test_agent").glob("*.jsonl"))
                     for l in f.read_text().splitlines()]
            assert lines and {"request", "status", "steps", "final", "rules"} <= set(lines[-1]), lines[-1].keys()
            assert lines[-1]["rules"] and len(lines[-1]["rules"]) == 8, lines[-1]["rules"]
            print("  ✅ 每句話都寫進 runs/agent/*.jsonl（指令、每一步、決策時間、結果、真實位置、規則版本）")
        print("全部通過")
    finally:
        task.cancel()
        server.close()
        srv.shutdown()


asyncio.run(main())

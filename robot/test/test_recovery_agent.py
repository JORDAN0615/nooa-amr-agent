"""Agent 接手重新定位的測試（假 Perceptor；模型換成照劇本回答的假決策者，不用真的 LLM、不用真車）。

執行：uv run python -m robot.test.test_recovery_agent
"""
import asyncio
import math

from robot.fake_rosbridge import serve
from robot.localization import LocalizationService, RelocalizationPolicy
from robot.recovery_agent import RecoveryAction, agentic_recover, validate, RecoverySession
from robot.ros2_backend import Ros2Backend

PORT = 9194
URL = f"ws://127.0.0.1:{PORT}"
X0, Y0_, H0 = 1.02, -0.31, -113.0


def rel(fake) -> float:
    return (fake.yaw - H0 + 180) % 360 - 180


def heading_is(deg, tol=10.0):
    return lambda f: abs((f.yaw - H0 - deg + 180) % 360 - 180) <= tol


class Script:
    """照劇本回答；記下每一輪看到的狀況，讓測試檢查 agent 有沒有拿到正確的資訊。"""

    def __init__(self, *actions, fail=False):
        self.actions = list(actions)
        self.seen = []
        self.fail = fail

    async def decide(self, obs, image_path):
        self.seen.append(obs)
        assert image_path.exists()
        if self.fail:
            raise RuntimeError("model endpoint down")
        return self.actions.pop(0) if self.actions else RecoveryAction(skill="ask_human", reason="script done")


def A(skill, **kw):
    return RecoveryAction(skill=skill, reason=kw.pop("reason", "test"), **kw)


async def reset(fake, be):
    fake.x, fake.y, fake.yaw = X0, Y0_, H0
    fake.vgl_match_if = lambda f: True
    fake.vgl_offsets, fake.vgl_count = [(0.0, 0.0, 0.0)], 0
    fake.spin_blocked_if = lambda t: False
    fake.shift_blocked_if = lambda d: False
    await asyncio.sleep(0.8)
    fake.set_reported(*fake.true_pose())
    fake.spins.clear()
    fake.shifts.clear()
    be.reset_drift_history()
    be.clear_unexpected_vgl()
    be.clear_human_relocalize_lock()
    await asyncio.sleep(1.5)
    assert be.localization_health()["ok"], be.localization_health()


async def main():
    fake, server, task = await serve(PORT)
    fake.x, fake.y, fake.yaw = X0, Y0_, H0
    fake.vgl_delay_s = 0.3
    try:
        async with Ros2Backend(url=URL) as be:
            cfg = be.cfg["relocalization"]
            cfg.update(verify_watch_s=1, vgl_timeout_s=1.5, max_auto_per_window=99)
            cfg["scan"].update(settle_s=0.3, vgl_timeout_s=1.5)
            cfg["agent"].update(image_dir="runs/test_recovery_images", time_budget_s=120, log_dir="runs/test_recovery")
            svc = LocalizationService(be)
            await svc.start()
            policy = RelocalizationPolicy(cfg)
            log = lambda *a: None
            await asyncio.sleep(2.0)

            async def run(decider):
                return await agentic_recover(be, svc, policy, decider, log, problem="test")

            # 1. 原地再試一次就好了 → 不用問模型
            d = Script()
            r = await run(d)
            assert r.accepted and d.seen == [] and fake.spins == [], (r, d.seen)
            print("  ✅ 第 0 步原地再試就成功：不呼叫模型、車子不動")
            await reset(fake, be)

            # 2. 原地不行 → agent 看畫面決定左轉 45° → 配對到
            fake.vgl_match_if = heading_is(45)
            d = Script(A("turn_and_try", direction="left", angle_deg=45, reason="shelves on the left"))
            r = await run(d)
            assert r.accepted and fake.spins == [45.0], (r, fake.spins)
            o = d.seen[0]
            assert o.history[0].skill == "relocalize_here" and "no cuVGL match" in o.history[0].outcome, o.history
            print("  ✅ 原地不行 → agent 選左轉 45° → 配對到、套用；agent 看得到第 0 步的失敗原因")
            await reset(fake, be)

            # 3. 一個方法沒用就換：左轉 45° 沒用 → 再左轉 45°（朝向 +90）→ 配對到
            fake.vgl_match_if = heading_is(90)
            d = Script(A("turn_and_try", direction="left", angle_deg=45),
                       A("turn_and_try", direction="left", angle_deg=45))
            r = await run(d)
            assert r.accepted and fake.spins == [45.0, 45.0], (r, fake.spins)
            o = d.seen[1]
            assert abs(o.heading_deg - 45) < 2 and any(abs(t - 45) < 2 for t in o.tried_headings_deg), o
            assert abs(o.turn_budget_left_deg - (360 - 45)) < 2, o.turn_budget_left_deg
            print("  ✅ 第一個方法沒用 → agent 拿到更新後的狀況（朝向、試過的方向、剩餘預算）→ 換方法 → 成功")
            await reset(fake, be)

            # 4. 轉了配對到但被檢查擋下（誤配對 2 m）→ agent 改成後退 0.3 m → 成功
            fake.vgl_offsets = [(2.0, 0.0, 0.0)]
            fake.vgl_match_if = lambda f: True
            async def fix_after_shift():
                while not fake.shifts:
                    await asyncio.sleep(0.05)
                fake.vgl_offsets, fake.vgl_count = [(0.0, 0.0, 0.0)], 0
            fixer = asyncio.create_task(fix_after_shift())
            d = Script(A("shift_and_try", direction="backward", distance_m=0.3, reason="too close to boxes"))
            r = await run(d)
            fixer.cancel()
            assert r.accepted and fake.shifts == [-0.3], (r, fake.shifts)
            assert "plausible" in d.seen[0].history[0].outcome, d.seen[0].history[0]
            p = be._pose()
            assert math.hypot(p["x"] - fake.x, p["y"] - fake.y) < 0.05, (p, fake.x, fake.y)
            print("  ✅ 誤配對被檢查擋下 → agent 看到原因、改成後退 0.3 m 換視角 → 成功，位置正確")
            await reset(fake, be)

            # 5. 不合格的決定會被擋下並告訴 agent 原因，agent 下一輪修正
            fake.vgl_match_if = heading_is(-30)
            d = Script(A("turn_and_try", direction="left", angle_deg=60),
                       A("turn_and_try", direction="right", angle_deg=30))
            r = await run(d)
            assert r.accepted and fake.spins == [-30.0], (r, fake.spins)
            last = d.seen[1].history[-1]
            assert "REJECTED" in last.outcome and "angle_deg must be one of" in last.outcome, last
            print("  ✅ agent 給 60°（不在清單）→ 執行前就擋下、把原因告訴 agent → 下一輪改成右 30° → 成功")
            await reset(fake, be)

            # 6. 轉向被擋（會撞）→ agent 看到 blocked、改別的方法
            fake.spin_blocked_if = lambda target: (target - H0 + 180) % 360 - 180 > 10
            fake.vgl_match_if = heading_is(-45)
            d = Script(A("turn_and_try", direction="left", angle_deg=45),
                       A("turn_and_try", direction="right", angle_deg=45))
            r = await run(d)
            assert r.accepted and fake.spins == [45.0, -45.0], (r, fake.spins)
            assert d.seen[1].blocked and "blocked" in d.seen[1].history[-1].outcome, d.seen[1]
            print("  ✅ 左轉會撞（Nav2 中止）→ agent 看到 blocked → 改右轉 → 成功")
            await reset(fake, be)

            # 7. agent 判斷沒辦法了 → 交給人：還原、停著
            fake.vgl_match_if = lambda f: False
            d = Script(A("ask_human", reason="blank walls in every direction"))
            r = await run(d)
            assert not r.accepted and "handed over" in r.reason and fake.spins == [], r
            assert not be.localization_health()["ok"]       # cuVGL 還在找 → 不准開車
            print("  ✅ agent 判斷沒辦法 → 交給人：還原、停車；cuVGL 還在找，不准開車")
            await reset(fake, be)

            # 8. 模型掛掉 → 改用固定流程（左 45、右 90）
            fake.vgl_match_if = heading_is(-45)
            d = Script(fail=True)
            r = await run(d)
            assert r.accepted and fake.spins == [45.0, -90.0], (r, fake.spins)
            assert "[fallback]" in r.scan[1]["reason"], r.scan[1]
            print("  ✅ 模型掛掉 → 改用固定流程擺頭 → 成功")
            await reset(fake, be)

            # 9. 預算用完 → 強制交給人
            fake.vgl_match_if = lambda f: False
            cfg["agent"]["max_steps"] = 3
            d = Script(A("turn_and_try", direction="left", angle_deg=90),
                       A("turn_and_try", direction="left", angle_deg=90),
                       A("turn_and_try", direction="left", angle_deg=90),
                       A("turn_and_try", direction="left", angle_deg=90))
            r = await run(d)
            cfg["agent"]["max_steps"] = 6
            assert not r.accepted and "used all 3 steps" in r.reason and len(fake.spins) == 3, (r, fake.spins)
            print("  ✅ 用完 3 步還是不行 → 強制交給人，不會無限嘗試")
            await reset(fake, be)

            # 10b. 模型太慢 → 逾時，改用固定流程
            class Slow(Script):
                async def decide(self, obs, image_path):
                    await asyncio.sleep(5)
            fake.vgl_match_if = heading_is(45)
            cfg["agent"]["decide_timeout_s"] = 0.5
            r = await run(Slow())
            cfg["agent"]["decide_timeout_s"] = 40
            assert r.accepted and fake.spins == [45.0] and "[fallback]" in r.scan[1]["reason"], (r, fake.spins)
            print("  ✅ 模型決策逾時 → 改用固定流程 → 成功")
            await reset(fake, be)

            # 10. validate 的其他規則
            s = RecoverySession(be, svc, policy, log)
            s.tried = [0.0, 0.0]
            assert "already tried twice" in validate(A("relocalize_here"), s)
            assert "not searching" in validate(A("wait_for_vgl", wait_s=10), s)
            s.shifted = 0.4
            assert "shift budget" in validate(A("shift_and_try", direction="forward", distance_m=0.3), s)
            s.fixed_used = True
            assert "already used" in validate(A("scan_fixed"), s)
            assert "turn_and_try needs" in validate(A("turn_and_try", direction="forward", angle_deg=45), s)
            print("  ✅ 規則：同一處最多原地試兩次、沒在找不能等、移動有累計上限、固定流程只用一次、參數要對")
            await reset(fake, be)

            def initialposes():
                return sum(1 for t, _ in fake.received if t == "/initialpose")

            # 11. 2026-12-01：cuVGL 很一致、卻離推算位置 5 m → 停下交給人（附兩個候選），不再試、不寫錯的位置
            fake.vgl_offsets, fake.vgl_count = [(5.0, 0.0, 0.0)], 0
            before = be._pose()
            d = Script(A("turn_and_try", direction="left", angle_deg=45))
            r = await run(d)
            assert not r.accepted and "consistently says" in r.reason and "A person must" in r.reason, r.reason
            assert d.seen == [], "conflict must stop before asking the model for more steps"
            assert any(k.startswith("vgl_t") for k in r.candidates) and "dead_reckoned" in r.candidates, r.candidates
            p = be._pose()
            assert math.hypot(p["x"] - before["x"], p["y"] - before["y"]) < 0.15, (p, before)
            # 2026-12-09：衝突拒絕後（即使 undo 寫了 /initialpose 把 guard 洗成 ok），localization_health 仍必須鎖定不健康，
            # 直到操作員從外部再發一次 /initialpose（pose_estimates 增加）才解鎖！
            h_locked = be.localization_health()
            assert not h_locked["ok"] and "waiting for human relocalization" in h_locked["why"], h_locked
            await svc.apply(svc.current_pose())
            await asyncio.sleep(1.2)
            h_unlocked = be.localization_health()
            assert h_unlocked["ok"], h_unlocked
            print("  ✅ cuVGL 一致但離推算位置 5 m → 停下交給人看圖選、鎖住導航不讓 undo 洗白成綠燈；外部人工重設後自動解鎖")
            await reset(fake, be)

            # 12. 配對不到：沒有改動就不寫 /initialpose（以前每失敗一次都把推算位置寫回去）
            fake.vgl_match_if = lambda f: False
            n0 = initialposes()
            r = await run(Script(A("ask_human", reason="nothing to see")))
            assert not r.accepted and initialposes() == n0, (initialposes() - n0)
            print("  ✅ 配對不到、地圖位置沒變 → 不寫 /initialpose（不再把推算位置一直寫回去）")
            await reset(fake, be)

            # 13. 正前方太近（0.6 m，對著紙箱）→ 不觸發 cuVGL，告訴 agent 先轉向；轉了之後才試
            fake.set_depth(lambda u, v: 600)
            async def open_after_turn():
                while not fake.spins:
                    await asyncio.sleep(0.05)
                fake.set_depth(lambda u, v: 3000)
            opener = asyncio.create_task(open_after_turn())
            n_vgl = fake.vgl_count
            d = Script(A("turn_and_try", direction="left", angle_deg=90))
            r = await run(d)
            opener.cancel()
            assert "too close" in d.seen[0].history[0].outcome, d.seen[0].history[0]
            assert r.accepted and fake.spins == [90.0], (r, fake.spins)
            print("  ✅ 正前方 0.6 m（紙箱）→ 不觸發 cuVGL、agent 看到「太近」→ 轉 90° 再試 → 成功")
            fake.set_depth(lambda u, v: 2000)

            # 15. 假警報後：cuVGL 兩次都在目前位置附近，就算 cuVSLAM 沒確認，也直接判定定位正常、不寫位置
            await reset(fake, be)
            fake.vgl_offsets, fake.vgl_count = [(0.05, 0.0, 0.0)], 0
            fake.vgl_slam_log = False
            n0 = initialposes()
            r = await run(Script())
            fake.vgl_slam_log = True
            assert r.accepted and "confirms the current pose" in r.reason and initialposes() == n0, (r.reason, initialposes() - n0)
            print("  ✅ cuVGL 確認目前位置（cuVSLAM 沒確認也一樣）→ 判定正常、不寫 /initialpose")

            # 14. 每次修復都寫一行紀錄（每一步、每道檢查、每次寫入位置和原因）
            import json
            from pathlib import Path
            rec = json.loads(sorted(Path("runs/test_recovery").glob("*.jsonl"))[-1].read_text().splitlines()[-1])
            kinds = {e["event"] for e in rec["events"]}
            assert rec["accepted"] and {"view_check", "try", "confirmed_current"} <= kinds, (rec["accepted"], kinds)
            print("  ✅ 修復紀錄 runs/recovery/*.jsonl：每一步、每道檢查、每次寫入位置和原因")
        print("全部通過")
    finally:
        task.cancel()
        server.close()


asyncio.run(main())

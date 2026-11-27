"""最基本的版本：下 prompt → LLM 規劃要去哪些點 → 直接發給 Perceptor 開始走（不用人確認）。

    uv run python -m robot.simple_nav "去 shelf B，再回 dock"
    uv run python -m robot.simple_nav --url ws://127.0.0.1:9090 "去 shelf B"   # 本機假 Perceptor
    uv run python -m robot.simple_nav --dry-run "去主管座位"                   # 只規劃、不發送，車子不會動

分工：
  LLM（NavPlanner.plan）只做一件事：把一句話變成「依序要去的點」。它不呼叫任何工具，
    也碰不到機器人；地點和座標用「參數」直接給它看。
  orchestration（go 函式，一般 Python）：確認感知 → 叫 LLM 規劃 → 逐步發目標 → 有錯就停。
  Ros2Backend：驗證並發座標給 Perceptor，等它回報到達或失敗。
"""
from __future__ import annotations

import asyncio
import os
import sys

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")  # dummy: 172.17.5.206:8080 has no auth

from pydantic import BaseModel

from nooa import Agent, strategy
from nooa.strategies import PredictStrategy
from nooa.unifiedllm import get_llm_client

from robot.backend import RobotError
from robot.object_nav import go_to_object, make_locator
from robot.localization import LocalizationService, RelocalizationPolicy, recover_localization
from robot.ros2_backend import Ros2Backend
from robot.recovery_agent import LlmDecider, agentic_recover
from robot.scan import make_scan_strategy


# ── LLM 要交出來的東西（型別 = 規格，格式不對 NOOA 會自動重試）──────────
class Step(BaseModel):
    place: str | None = None      # 有名字的地點（優先用這個）
    x: float | None = None        # 只有使用者明確給座標時才填
    y: float | None = None
    yaw_deg: float | None = None
    object: str | None = None     # 前鏡頭看得到的東西（例如 "cardboard box"）：拍照 + 深度算出位置，停在它前面


class Plan(BaseModel):
    steps: list[Step]             # 依序要去的點；做不到就給空清單
    reason: str                   # 為什麼這樣規劃，或為什麼做不到


# ── System 2：LLM 規劃（Predict：一次回答，不寫程式、不用工具）────────────
class NavPlanner(Agent):
    """You turn an operator's request into an ordered list of navigation goals for a mobile robot."""

    @strategy(PredictStrategy())
    async def plan(self, request: str, places: dict[str, dict]) -> Plan:
        """Plan the goals for the request.
        `places` maps each known place name to its map pose (x, y in meters, yaw in degrees)
        and a `desc` of what is there. Match the request to a place only when its desc clearly
        names the same location; similar-sounding is not enough.
        Use x, y, yaw_deg only when the operator gives explicit coordinates (yaw 0 = +x / east,
        counter-clockwise positive; default 0 if not given).
        If the operator asks to go to a THING (an object such as a box, chair or cart) rather than a place,
        and it is not one of `places`, use a step with only `object` set to a short English description
        of it (e.g. "brown cardboard box"); the robot looks for it in its front camera and stops in front
        of it. Steps after an object step are fine (e.g. go to the box, then back to dock).
        If the request mentions a place that is not in `places` and is not a visible thing, return no
        steps and say why."""
        ...


# ── orchestration：固定流程，一般 Python ──────────────────────────────
def resolve(robot, step: Step) -> tuple[str, float, float, float]:
    """把一個步驟換成 (名稱, x, y, yaw)，用跟 Ros2Backend 一樣的規則檢查，但不送出。"""
    if step.object:
        raise RobotError("object steps are located from the camera at run time")
    if step.place:
        if step.place not in robot.places:
            raise RobotError(f"Unknown place '{step.place}'. Allowed places: {list(robot.places)}.")
        p = robot.places[step.place]
        return step.place, p["x"], p["y"], p["yaw"]
    if step.x is None or step.y is None:
        raise RobotError(f"Step has neither a place nor x/y: {step}")
    b = robot.cfg["bounds"]
    if not (b["x_min"] <= step.x <= b["x_max"] and b["y_min"] <= step.y <= b["y_max"]):
        raise RobotError(f"Pose ({step.x}, {step.y}) is outside the allowed area {b}.")
    return "pose", step.x, step.y, step.yaw_deg or 0.0


async def go(request: str, url: str | None = None, dry_run: bool = False) -> None:
    llm = get_llm_client("deepseek")
    try:
        async with Ros2Backend(url=url) as robot:
            await asyncio.sleep(0.3)                      # 等第一批 topic

            # 1. 確認感知正常、定位健康（固定步驟，不交給 LLM）
            await robot.start_cuvslam()
            await robot.start_nvblox()
            reloc_cfg = robot.cfg.get("relocalization", {})
            svc = policy = scan = shadow = None
            if reloc_cfg.get("enabled") and not dry_run:
                svc = LocalizationService(robot)
                await svc.start()
                policy = RelocalizationPolicy(reloc_cfg)
                scan, shadow = make_scan_strategy(reloc_cfg, llm)
            await asyncio.sleep(1.2)                      # 定位狀態約 1 Hz，等至少一則

            async def relocalize() -> bool:
                """定位不健康時：自動重新定位。成功回 True；失敗時已還原並停著，回 False。"""
                if svc is None:
                    return False
                problem = robot.localization_health().get("why", "")
                use_agent = reloc_cfg.get("agent", {}).get("enabled", False)
                print("定位不健康，開始自動重新定位（" + ("agent 接手" if use_agent else "固定流程") + "）…")
                try:
                    if use_agent:
                        # System 2：agent 一步一步選技能（原地再試、擺頭、前後移、等 cuVGL…），沒用就換方法
                        r = await agentic_recover(robot, svc, policy, LlmDecider(llm), problem=problem)
                    else:
                        r = await recover_localization(robot, svc, policy, scan=scan, shadow=shadow)
                except RobotError as e:
                    print("無法自動重新定位：", e)
                    return False
                print(("✅ 已重新定位：" if r.accepted else "❌ 沒有自動套用：") + r.reason)
                for st in r.scan:
                    print("  步驟：", st)
                if not r.accepted:
                    print("候選位置：", {k: str(v) for k, v in r.candidates.items()})
                    print("請在現場確認車子實際位置後，再手動重新定位。")
                return r.accepted

            try:
                health = await robot.wait_localization_settled()
            except RobotError as e:
                print("定位不健康：", e)
                if not await relocalize():
                    return
                health = await robot.wait_localization_settled()
            print("定位健康：", health.get("why"), f"(reason={health.get('reason')}, tilt={health.get('tilt')})")

            # 2. LLM 規劃：地點表當參數給它
            plan = await NavPlanner(llm=llm).plan(request, robot.places)
            print("計畫：", [s.model_dump(exclude_none=True) for s in plan.steps])
            print("理由：", plan.reason)
            if not plan.steps:
                print("沒有可執行的步驟，結束。")
                return

            # dry-run：做完所有檢查、印出會送的座標，但不發任何目標
            if dry_run:
                await robot._require_node("nav2")
                print("目前位置：", robot.localization())
                print("[dry-run] 以下目標會送給 Nav2（這次沒有送）：")
                for i, s in enumerate(plan.steps, 1):
                    if s.object:
                        if i > 1:
                            print(f"  第 {i} 步 找「{s.object}」：要等走到前一步才能拍照，dry-run 不算")
                            continue
                        try:                       # 車子不動：只拍照、算座標
                            fix = await go_to_object(robot, make_locator(robot.cfg, llm), s.object, go=False)
                            g = fix.goal
                            print(f"  第 {i} 步 {s.object}: x={g.x:.2f}, y={g.y:.2f}, yaw={g.yaw_deg:.0f}°")
                        except RobotError as e:
                            print(f"  第 {i} 步會被拒絕：{e}")
                            break
                        continue
                    try:
                        name, x, y, yaw = resolve(robot, s)
                        print(f"  第 {i} 步 {name}: x={x}, y={y}, yaw={yaw}°（frame {robot.cfg['frame_id']}）")
                    except RobotError as e:
                        print(f"  第 {i} 步會被拒絕：{e}")
                        break
                return

            # 3. 逐步發給 Perceptor；任何一步失敗就停，不讓 LLM 臨場發揮。
            #    唯一例外：因為定位不健康而停車時，自動重新定位成功後重試同一步（每步最多一次）。
            async def run_step(s) -> None:
                if s.object:
                    await go_to_object(robot, make_locator(robot.cfg, llm), s.object)
                elif s.place:
                    await robot.navigate(s.place)
                elif s.x is not None and s.y is not None:
                    await robot.navigate_pose(s.x, s.y, s.yaw_deg or 0.0)
                else:
                    raise RobotError(f"Step has neither a place nor x/y: {s}")

            for i, s in enumerate(plan.steps, 1):
                try:
                    await run_step(s)
                except RobotError as e:
                    if "ocalization" not in str(e) or robot.localization_health()["ok"]:
                        print(f"第 {i} 步失敗，停止：{e}")
                        break
                    print(f"第 {i} 步因定位停下：{e}")
                    if not await relocalize():
                        break
                    try:
                        await run_step(s)
                    except RobotError as e2:
                        print(f"第 {i} 步重試仍失敗，停止：{e2}")
                        break
                print(f"第 {i} 步完成：{robot.localization()}")

            print("後端紀錄：", robot.log)
    finally:
        await llm.aclose()


if __name__ == "__main__":
    args = sys.argv[1:]
    url, dry = None, False
    while args and args[0].startswith("--"):
        if args[0] == "--url":
            url, args = args[1], args[2:]
        elif args[0] == "--dry-run":
            dry, args = True, args[1:]
        else:
            sys.exit(f"unknown option {args[0]}")
    asyncio.run(go(" ".join(args), url, dry))

"""手動執行一次自動重新定位流程（真車測試用）。

uv run python -m robot.reloc_once --check          # 只看狀態，不觸發、不動
uv run python -m robot.reloc_once --advise         # 拍一張前鏡頭畫面，問模型會往哪轉（車子不動）
uv run python -m robot.reloc_once --spin 30        # 只測 Nav2 /spin：原地轉 30°（正值向左），會動
uv run python -m robot.reloc_once                  # agent 接手重新定位（會觸發 cuVGL、可能轉向或前後移、改動定位）
uv run python -m robot.reloc_once --fixed          # 改用固定流程（原地 → 固定順序擺頭）
uv run python -m robot.reloc_once --shift -0.2     # 只測 Nav2 /backup：後退 0.2 m（正值前進），會動
"""
import asyncio
import os
import sys

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")

from robot.localization import LocalizationService, RelocalizationPolicy, recover_localization
from robot.ros2_backend import Ros2Backend
from robot.recovery_agent import LlmDecider, agentic_recover
from robot.scan import ScanContext, VlmScan, make_scan_strategy


def _arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


async def main():
    from nooa.unifiedllm import get_llm_client
    llm = get_llm_client("deepseek")
    try:
        async with Ros2Backend() as be:
            svc = LocalizationService(be)
            await svc.start()
            await asyncio.sleep(7)                      # 累積健康錨點、/odom、nav status
            h = be.localization_health()
            print(f"定位：{h['why']}（reason={h.get('reason')}, tilt={h.get('tilt')}, "
                  f"偏移 {h.get('drift_m')} m / {h.get('drift_deg')}°）")
            print("目前位置：", svc.current_pose(), "｜推算位置：", be.dead_reckoned_pose() and
                  {k: round(v, 2) for k, v in be.dead_reckoned_pose()["pose"].items()})
            print("車子在動：", svc.moving(), "｜導航目標執行中：", svc.goal_active(),
                  "｜cuVGL 在背景找：", be.vgl_searching(),
                  "｜cuVSLAM：", be.cuvslam_stuck() or ("定位中 %.0f s" % be.cuvslam_localizing_s()
                                                    if be.cuvslam_localizing_s() is not None else "閒置／未知"))
            if "--check" in sys.argv:
                return
            cfg = be.cfg["relocalization"]
            if "--advise" in sys.argv:
                v = VlmScan(cfg["scan"], llm)
                a = await v.advise(ScanContext(), be)
                print("畫面：", v.last_image)
                print("模型建議：", a.model_dump(), "｜程式檢查：", v.validate(a, ScanContext()) or "ok")
                return
            if "--spin" in sys.argv:
                deg = float(_arg("--spin"))
                await svc.wait_still()
                await be.spin(deg)
                await svc.wait_still()
                print(f"✅ /spin {deg:+.0f}° 完成。後端紀錄：", be.log[-1])
                return
            if "--shift" in sys.argv:
                d = float(_arg("--shift"))
                await svc.wait_still()
                await be.shift(d)
                await svc.wait_still()
                print(f"✅ shift {d:+.2f} m 完成。後端紀錄：", be.log[-1])
                return
            policy = RelocalizationPolicy(cfg)
            if "--fixed" in sys.argv or not cfg.get("agent", {}).get("enabled"):
                scan, shadow = make_scan_strategy(cfg, llm)
                r = await recover_localization(be, svc, policy, scan=scan, shadow=shadow)
            else:
                r = await agentic_recover(be, svc, policy, LlmDecider(llm), problem=h.get("why", ""))
            print("結果：", "✅ 已套用" if r.accepted else "❌ 未套用", "—", r.reason)
            for st in r.scan:
                print("  步驟：", st)
            await asyncio.sleep(2)
            h = be.localization_health()
            print(f"之後定位：{h['why']}（reason={h.get('reason')}, tilt={h.get('tilt')}）｜位置：{svc.current_pose()}")
    finally:
        await llm.aclose()


asyncio.run(main())

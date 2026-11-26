"""手動執行一次自動重新定位流程（真車測試用）。

uv run python -m robot.reloc_once --check          # 只看狀態，不觸發、不動
uv run python -m robot.reloc_once --advise         # 拍一張前鏡頭畫面，問模型會往哪轉（車子不動）
uv run python -m robot.reloc_once --spin 30        # 只測 Nav2 /spin：原地轉 30°（正值向左），會動
uv run python -m robot.reloc_once                  # 執行完整流程（會觸發 cuVGL、可能擺頭、改動定位）
uv run python -m robot.reloc_once --strategy vlm   # 同上，擺頭方向由模型決定
"""
import asyncio
import os
import sys

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")

from robot.localization import LocalizationService, RelocalizationPolicy, recover_localization
from robot.ros2_backend import Ros2Backend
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
                  "｜cuVGL 在背景找：", be.vgl_searching())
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
            if "--strategy" in sys.argv:
                cfg["scan"]["strategy"] = _arg("--strategy")
            scan, shadow = make_scan_strategy(cfg, llm)
            r = await recover_localization(be, svc, RelocalizationPolicy(cfg), scan=scan, shadow=shadow)
            print("結果：", "✅ 已套用" if r.accepted else "❌ 未套用", "—", r.reason)
            for st in r.scan:
                print("  擺頭：", st)
            await asyncio.sleep(2)
            h = be.localization_health()
            print(f"之後定位：{h['why']}（reason={h.get('reason')}, tilt={h.get('tilt')}）｜位置：{svc.current_pose()}")
    finally:
        await llm.aclose()


asyncio.run(main())

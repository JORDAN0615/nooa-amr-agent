"""手動執行一次自動重新定位流程（真車測試用）。會觸發 cuVGL，改動車子的定位。

uv run python -m robot.reloc_once            # 執行
uv run python -m robot.reloc_once --check    # 只看狀態，不觸發
"""
import asyncio
import sys

from robot.localization import LocalizationService, RelocalizationPolicy, recover_localization
from robot.ros2_backend import Ros2Backend


async def main(check_only: bool):
    async with Ros2Backend() as be:
        svc = LocalizationService(be)
        await svc.start()
        await asyncio.sleep(7)                      # 累積健康錨點、/odom、nav status
        h = be.localization_health()
        print(f"定位：{h['why']}（reason={h.get('reason')}, tilt={h.get('tilt')}, "
              f"偏移 {h.get('drift_m')} m / {h.get('drift_deg')}°）")
        print("目前位置：", svc.current_pose(), "｜推算位置：", be.dead_reckoned_pose() and
              {k: round(v, 2) for k, v in be.dead_reckoned_pose()["pose"].items()})
        print("車子在動：", svc.moving(), "｜導航目標執行中：", svc.goal_active())
        if check_only:
            return
        r = await recover_localization(be, svc, RelocalizationPolicy(be.cfg["relocalization"]))
        print("結果：", "✅ 已套用" if r.accepted else "❌ 未套用", "—", r.reason)
        await asyncio.sleep(2)
        h = be.localization_health()
        print(f"之後定位：{h['why']}（reason={h.get('reason')}, tilt={h.get('tilt')}）｜位置：{svc.current_pose()}")


asyncio.run(main("--check" in sys.argv))

"""Ros2Backend 對假 rosbridge 的測試（不用 LLM、不用真機）。

執行：uv run python -m robot.test.test_ros2_backend
"""
import asyncio
import math
import time

from robot.backend import RobotError
from robot.fake_rosbridge import serve
from robot.ros2_backend import Ros2Backend as _Ros2Backend

PORT = 9191
URL = f"ws://127.0.0.1:{PORT}"

# 測試用的假地點與範圍，不依賴 perceptor.yaml 裡真實地圖的設定
TEST_PLACES = {"dock": {"x": 0.0, "y": 0.0, "yaw": 0}, "shelf_a": {"x": 4.0, "y": 1.5, "yaw": 90},
               "shelf_b": {"x": 4.0, "y": -1.5, "yaw": -90}, "workbench": {"x": 1.0, "y": 3.0, "yaw": 180}}
TEST_BOUNDS = {"x_min": -5.0, "x_max": 20.0, "y_min": -10.0, "y_max": 10.0}


def Ros2Backend(**kw):
    be = _Ros2Backend(**kw)
    be.places = be.cfg["places"] = TEST_PLACES
    be.cfg["bounds"] = TEST_BOUNDS
    return be


async def expect_error(coro, contains: str) -> str:
    try:
        await coro
    except RobotError as e:
        assert contains in str(e), f"錯誤訊息不對：{e}"
        return str(e)
    raise AssertionError(f"應該要丟 RobotError（{contains}）")


async def check(name, fn):
    await fn()
    print(f"  ✅ {name}")


def unit_missed_localization_result():
    """2026-12-03：cuVSLAM 失敗兩次才成功，UI 漏收一則「失敗」→ 舊的那筆一直沒關，成功又關錯筆 → 卡在「定位中」。"""
    be = _Ros2Backend(url=URL)
    log = lambda msg: be._on_rosout({"name": "visual_slam_node", "msg": msg})
    trying = "Trying to localize in map '/x/cuvslam_map' around [0.05, 1.75, 0.0]"
    log(trying)                                    # 第 1 次
    # （漏收）Failed to localize in map. Error 3
    log(trying)                                    # 第 2 次
    log("Failed to localize in map. Error 3")
    log(trying)                                    # 第 3 次
    assert be.cuvslam_localizing_s() is not None
    log("Successfully localized at {0.051792, 1.752908, -0.021087}")
    assert be.cuvslam_localizing_s() is None, be._loc_events
    last = [e for e in be._loc_events if e["end"] is not None][-1]
    assert last["ok"] and last["xy"] == (0.051792, 1.752908), last
    print("  ✅ 漏收一則定位結果也不會卡在「定位中」")


def unit_tf_gap_and_grace():
    """2026-12-03：導航中 odom->base_link 晚到 1.5 s 就被當成定位壞掉停車。短暫空檔要有寬限，也要分得出出在哪。"""
    from robot.ros2_backend import TfBuffer
    tb = TfBuffer()
    def tf(stamp):
        return {"transforms": [{"header": {"frame_id": "odom", "stamp": {"sec": int(stamp), "nanosec": int(stamp % 1 * 1e9)}},
                                "child_frame_id": "base_link",
                                "transform": {"translation": {"x": 0, "y": 0, "z": 0},
                                              "rotation": {"x": 0, "y": 0, "z": 0, "w": 1}}}]}
    t0 = time.monotonic()
    tb.update(tf(100.0))
    tb._links["base_link"] = tb._links["base_link"][:4] + (t0 - 1.5,)    # 假裝上一則 1.5 s 前到
    tb.update(tf(100.1))                                                # 車上時間戳只差 0.1 s → 路上卡住
    assert tb.gaps[-1]["where"] == "network/rosbridge", tb.gaps
    tb._links["base_link"] = tb._links["base_link"][:4] + (time.monotonic() - 1.5,)
    tb.update(tf(101.5))                                                # 時間戳也跳 1.4 s → 車上晚發
    assert tb.gaps[-1]["where"] == "robot (published late)", tb.gaps
    print("  ✅ TF 空檔分得出是車上晚發還是 rosbridge／WiFi 卡住")


async def main():
    unit_missed_localization_result()
    unit_tf_gap_and_grace()
    fake, server, task = await serve(PORT)
    try:
        async with Ros2Backend(url=URL) as be:
            await asyncio.sleep(0.3)   # 等第一批 topic

            async def nav_before_perception():
                await expect_error(be.navigate("shelf_a"), "cuVSLAM")

            async def perception():
                await be.start_cuvslam()
                await be.start_nvblox()
                assert be.cuvslam and be.nvblox

            async def nav_named():
                await be.navigate("shelf_a")
                loc = be.localization()
                assert loc["place"] == "shelf_a" and be.place == "shelf_a", loc
                assert abs(loc["yaw_deg"] - 90) < 1, loc
                topic, goal = fake.received[-1]
                assert topic == "/goal_pose" and goal["header"]["frame_id"] == "map"

            async def unknown_place():
                await expect_error(be.navigate("loading_bay"), "Unknown place")

            async def pose_outside_bounds():
                await expect_error(be.navigate_pose(100, 0, 0), "outside the allowed area")

            async def nav_pose():
                await be.navigate_pose(2.0, -1.0, 45)
                loc = be.localization()
                assert math.dist((loc["x"], loc["y"]), (2.0, -1.0)) < 0.1 and be.place == "between places", loc

            async def aborted():
                msg = await expect_error(be.navigate_pose(16.0, 0.0, 0), "ABORTED")
                assert "blocked" in msg

            async def retry_limit():
                await expect_error(be.navigate_pose(16.0, 0.0, 0), "ABORTED")   # 第 2 次失敗
                await expect_error(be.navigate_pose(16.0, 0.0, 0), "already failed 2 times in this request")
                n = len(fake.goals)
                be.new_mission()                                                  # 下一句話：可以再試
                await expect_error(be.navigate_pose(16.0, 0.0, 0), "ABORTED")
                assert len(fake.goals) == n + 1, "下一句話應該真的再送一次目標"

            async def cancel_mid_way():
                fake.speed = 0.5
                nav = asyncio.create_task(be.navigate("workbench"))
                await asyncio.sleep(0.6)
                await be.cancel()
                await expect_error(nav, "CANCELED")
                fake.speed = 5.0

            async def estop():
                fake.speed = 0.5
                nav = asyncio.create_task(be.navigate("workbench"))
                await asyncio.sleep(0.6)
                n0 = len(fake.received)
                t0 = time.monotonic()
                out = await be.estop(hold_s=0.5)
                assert time.monotonic() - t0 < 2.5, out
                await expect_error(nav, "CANCELED")
                got = fake.received[n0:]
                zeros = [m for t, m in got if t == "/cmd_vel" and m["linear"]["x"] == 0 and m["angular"]["z"] == 0]
                assert len(zeros) >= 5, len(zeros)                                    # 連發零速度
                assert any(t == "/follow_person/cmd" and '"stop"' in m["data"] for t, m in got)   # 跟隨也停
                assert "cancelled /navigate_to_pose" in out, out
                await expect_error(be.navigate("workbench"), "Emergency stop is engaged")   # 鎖住
                await expect_error(be.spin(30), "Emergency stop is engaged")
                be.estop_release()
                fake.speed = 5.0
                be._failures.clear()            # 前面兩次取消都算失敗次數
                await be.navigate("workbench")                                        # 解除後照常

            async def tf_pose():
                # 只看 odom→base_link 會錯；組上 map→odom 後要等於真實 map 位置
                await asyncio.sleep(0.3)     # 等上一項（中途取消）後的 TF 更新
                ox, oy, _ = fake.odom_to_base()
                loc = be.localization()
                assert math.dist((ox, oy), (loc["x"], loc["y"])) > 0.5, "odom 跟 map 應該不同（測試前提）"
                assert math.dist((loc["x"], loc["y"]), (fake.x, fake.y)) < 0.02, (loc, fake.x, fake.y)
                assert abs(loc["yaw_deg"] - fake.yaw) < 0.5, (loc, fake.yaw)

            async def tf_lost():
                fake.tf_alive = False
                await asyncio.sleep(1.3)
                msg = await expect_error(be.navigate("dock"), "position in the map is unknown")
                assert "old" in msg, msg
                fake.tf_alive = True
                await asyncio.sleep(0.3)

            async def health_jump():
                fake.health = {"reason": "unlocalized", "tilt": 0.4, "localized": "True"}   # jump 現在先只靠輪子（test_wheel_only）
                await asyncio.sleep(0.3)
                n = len(fake.received)
                await expect_error(be.navigate("dock"), "reason=unlocalized")
                assert len(fake.received) == n, "定位不健康時不應該送出任何目標"
                fake.health = {"reason": "ok", "tilt": 0.4, "localized": "True"}
                await asyncio.sleep(0.3)

            async def health_tilt():
                fake.health = {"reason": "ok", "tilt": 23.0, "localized": "True"}
                await asyncio.sleep(0.3)
                await expect_error(be.navigate("dock"), "tilt=23.0")
                fake.health = {"reason": "ok", "tilt": 0.4, "localized": "True"}
                await asyncio.sleep(0.3)

            async def tf_grace():
                # 純 cuVSLAM 模式：TF 停 1.5 s 不算壞；停超過 1 s 太舊 + 2.5 s 寬限才算，而且訊息說是資料延遲
                fake.health_alive = False                      # 沒有 guard
                mode = be.health_cfg.get("without_guard"); be.health_cfg["without_guard"] = "vslam"
                await asyncio.sleep(3.3)
                assert be.localization_health()["ok"], be.localization_health()
                fake.tf_alive = False
                await asyncio.sleep(2.5)                       # 太舊 1.5 s，寬限內
                h = be.localization_health(); assert h["ok"], h
                await asyncio.sleep(2.5)                       # 太舊 4 s，超過寬限
                h = be.localization_health()
                assert not h["ok"] and "position not updated" in h["why"] and not h["other_problems"], h
                fake.tf_alive = True
                await asyncio.sleep(0.5)
                h = be.localization_health(); assert h["ok"], h
                assert be.tf.gaps and be.tf.gaps[-1]["arrive_gap_s"] > 4, be.tf.gaps[-1:]
                if mode is None:
                    be.health_cfg.pop("without_guard")
                else:
                    be.health_cfg["without_guard"] = mode
                fake.health_alive = True
                await asyncio.sleep(0.5)

            async def health_stale():
                fake.health_alive = False
                await asyncio.sleep(3.3)
                mode = be.health_cfg.pop("without_guard", None)
                await expect_error(be.navigate("dock"), "no /planar_map_odom/status")   # 嚴格：沒 guard 就不出發
                be.health_cfg["without_guard"] = "vslam"                                 # 二樓純 VO：改看 cuVSLAM
                h = be.localization_health()
                assert h["ok"] and h["why"] == "ok (cuVSLAM only, no guard)", h
                if mode is None:
                    be.health_cfg.pop("without_guard")
                fake.health_alive = True
                await asyncio.sleep(0.3)

            async def settling_short():
                # settling 幾秒後恢復：不能停車，要照常到達
                fake.speed = 0.5
                nav = asyncio.create_task(be.navigate("shelf_b"))
                await asyncio.sleep(0.8)
                fake.health = {"reason": "settling", "tilt": 5.0, "localized": "True"}
                await asyncio.sleep(2.5)
                fake.health = {"reason": "settled", "tilt": 0.8, "localized": "True"}
                await nav
                assert be.place == "shelf_b", be.localization()
                fake.health = {"reason": "ok", "tilt": 0.4, "localized": "True"}
                fake.speed = 5.0

            async def settling_too_long():
                be.health_cfg["transient_reasons"] = {"settling": 2.0}
                fake.speed = 0.3
                nav = asyncio.create_task(be.navigate("workbench"))
                await asyncio.sleep(0.8)
                fake.health = {"reason": "settling", "tilt": 1.0, "localized": "True"}
                await expect_error(nav, "settling for")
                fake.health = {"reason": "ok", "tilt": 0.4, "localized": "True"}
                be.health_cfg["transient_reasons"] = {"settling": 8.0}
                fake.speed = 5.0
                await asyncio.sleep(0.5)

            async def settling_at_start():
                # 出發時正在 settling：先等，恢復後才送目標
                fake.health = {"reason": "settling", "tilt": 1.0, "localized": "True"}
                await asyncio.sleep(0.3)
                async def recover():
                    await asyncio.sleep(1.5)
                    fake.health = {"reason": "settled", "tilt": 0.5, "localized": "True"}
                asyncio.create_task(recover())
                t0 = time.monotonic()
                await be.navigate("dock")
                assert time.monotonic() - t0 > 1.2, "應該先等 settling 結束再出發"
                fake.health = {"reason": "ok", "tilt": 0.4, "localized": "True"}

            async def health_mid_drive():
                fake.speed = 0.5
                nav = asyncio.create_task(be.navigate("shelf_a"))
                await asyncio.sleep(1.0)
                fake.health = {"reason": "unlocalized", "tilt": 23.0, "localized": "True"}   # tilt/jump 先只靠輪子（test_wheel_only）
                await expect_error(nav, "localization became unhealthy")
                assert "cancel all nav goals" in be.log, be.log
                fake.health = {"reason": "ok", "tilt": 0.4, "localized": "True"}
                fake.speed = 5.0
                await asyncio.sleep(0.5)

            async def no_arm():
                await expect_error(be.arm_to("pick"), "no arm")

            be.cfg["max_goals_per_mission"] = 99   # 這組測試會送很多目標；上限另外測
            for name, fn in [("感知未確認前拒絕導航", nav_before_perception),
                             ("確認 cuVSLAM / nvblox", perception),
                             ("導航到有名字的地點 + 朝向正確", nav_named),
                             ("拒絕未知地點", unknown_place),
                             ("拒絕範圍外座標", pose_outside_bounds),
                             ("導航到任意座標", nav_pose),
                             ("Nav2 ABORTED 轉成清楚的錯誤", aborted),
                             ("同一句話裡同一目標失敗 2 次後拒絕再送，下一句話可以再試", retry_limit),
                             ("中途取消", cancel_mid_way),
                             ("緊急停止：零速度、跟隨停、取消目標、鎖住直到解除", estop),
                             ("TF 組出的 map 位置 = 真實位置（不是 odom）", tf_pose),
                             ("TF 斷掉時拒絕導航", tf_lost),
                             ("純 cuVSLAM：TF 短暫晚到有寬限，太久才算（而且說是資料延遲）", tf_grace),
                             ("定位 reason=unlocalized 時不出發、不送目標", health_jump),
                             ("定位傾斜 23° 時不出發", health_tilt),
                             ("定位狀態訊息斷掉時不出發", health_stale),
                             ("行進中定位變壞：取消目標停車", health_mid_drive),
                             ("行進中短暫 settling：不停車、照常到達", settling_short),
                             ("settling 持續太久：取消目標停車", settling_too_long),
                             ("出發時 settling：等恢復後才送目標", settling_at_start),
                             ("沒有手臂時拒絕手臂指令", no_arm)]:
                await check(name, fn)
            print("後端紀錄：", be.log)

        # 新連線的 backend 沒看過之前的 goal（status 只在變化時發送），列表裡有一堆舊的已完成 goal，
        # 而且最新的排在最前面：要能認出自己的 goal，不能把舊的 SUCCEEDED 當成「到了」
        async with Ros2Backend(url=URL) as be:
            await be.start_cuvslam(); await be.start_nvblox()
            fake.speed = 0.5
            t0 = time.monotonic()
            await be.navigate("shelf_b")
            assert time.monotonic() - t0 > 1.0, "太快回報到達：可能認錯成舊的 goal"
            assert be.place == "shelf_b", be.localization()
            fake.speed = 5.0
            print("  ✅ 列表裡有沒看過的舊 goal 時，仍然認得出自己的 goal")

        async with Ros2Backend(url=URL) as be:
            be.cfg["max_goals_per_mission"] = 1
            await be.start_cuvslam(); await be.start_nvblox()
            await be.navigate("shelf_a")
            await expect_error(be.navigate("dock"), "Goal limit reached")
            print("  ✅ 超過每次任務的目標上限時拒絕")

        # cuVSLAM 沒在追蹤 / nvblox 沒啟動
        fake.tracking = False
        async with Ros2Backend(url=URL) as be:
            await expect_error(be.start_cuvslam(), "not tracking")
            print("  ✅ cuVSLAM 沒在追蹤時拒絕")
        fake.tracking, fake.nodes = True, ["/bt_navigator"]
        async with Ros2Backend(url=URL) as be:
            await be.start_cuvslam()
            await expect_error(be.start_nvblox(), "/nvblox_node is not running")
            print("  ✅ nvblox 沒在跑時拒絕")

        # 還有人在等同一個 topic（wait_message／stream）時，snapshot 做完不取消訂閱
        async with Ros2Backend(url=URL) as be:
            topic = be.cfg["camera"]["color_image"]
            other = be.ros.stream(topic)                     # 例如同時在抓 RGBD
            await be.snapshot("runs/test_ros2_backend/snap.jpg")
            assert topic in be.ros._subscribed, "另一個還在等：不能取消訂閱"
            be.ros.unstream(topic, other)
            await be.ros.unsubscribe(topic)
            assert topic not in be.ros._subscribed, "都用完了才取消"
            print("  ✅ 同一個 topic 還有人在等時，先做完的不會把訂閱取消掉")

        # /rosout 每則只處理一次（以前 vgl_guard 關掉時 LocalizationService 會再掛一次）
        from robot.localization import LocalizationService
        async with Ros2Backend(url=URL) as be:
            be.vgl_guard = {**be.vgl_guard, "enabled": False}
            await LocalizationService(be).start()
            assert be.ros._callbacks["/rosout"].count(be._on_rosout) == 1, be.ros._callbacks["/rosout"]
            print("  ✅ /rosout 只處理一次（規劃失敗次數不會算兩倍）")

        await expect_error(Ros2Backend(url="ws://127.0.0.1:9").connect(), "Cannot reach rosbridge")
        print("  ✅ 連不到 rosbridge 時給清楚訊息")
        print("全部通過")
    finally:
        task.cancel()
        server.close()


asyncio.run(main())

# 建圖 agent（`robot/mapping_agent.py`）

讓 AMR 繞房間一圈，一邊在車上（MIC-732）錄 ROS bag，給之後的建圖流程（`recordings/run_zed_map_C.sh`）使用。

## 為什麼不是「每走一步問一次模型」

- 一次決策實測要 30–170 s（deepseek）。如果走一圈要問幾十次，整圈會慢到不能用。
- 模型估距離、估角度都不準，讓它直接出座標，車子走不準。

所以分工如下：**幾何交給程式，模型只做選擇和監督**。

| 層 | 誰 | 做什麼 |
|---|---|---|
| System 2 | `MappingPlanner`（NOOA Predict） | 看「costmap 俯視圖（畫好候選路線 A/B）＋前鏡頭畫面」，選路線代號和方向；出事時決定下一步 |
| System 1 | `MappingSession` 的技能 | `run_loop` / `move` / `look` / `bag`，確定性程式，各自帶安全檢查 |
| System 0 | Nav2 | 實際開車，會撞就中止 |

- **路線怎麼來**：`robot/mapping/loop_planner.py` 從 Nav2 global costmap 算出沿牆的一圈。
  1. 從車子所在的空地往外淹，得到「這個房間」能走到的範圍。
  2. 只保留離障礙物夠遠的格子。比 2 × clearance 還窄的門口過不去，所以門開著，路線也不會跑出房間。
  3. 從房間中心打射線，每條取最外面的安全格。房間中間有桌子，路線也會繞過桌子沿牆走。
  4. 合併、簡化成最多 16 個點，從離車子最近的點開始。最後繞回起點，再多走一個點，讓建圖時可以做 loop closure。
- **正常情況整圈只問模型 1 次**：模型選 `run_loop(candidate="A", finish_after=true)`，程式就自動開始錄製、逐點送 Nav2，回到起點後停止錄製並結束。
- **只有出事才把狀況交回模型**，例如連續兩個點到不了、錄製不健康、預算不夠。
- **準不準**：位置由 Nav2 和定位系統負責，程式到每個點都會確認。模型只從畫好的選項裡挑，不產生數字，所以不會因為模型估錯距離而走偏。

## 三種工具

| 工具 | 內容 | 安全檢查 |
|---|---|---|
| 控制移動 | `run_loop`：逐點 `navigate_pose`<br>`move`：Nav2 `/spin`、`/drive_on_heading`、`/backup`；超過 0.3 m 的直線移動會拆成多段 | Nav2 碰撞檢查；`navigate_pose` 自帶定位健康檢查和地圖範圍限制；沒在錄或錄製不健康就不准動；有行駛、轉角、目標數預算 |
| 看畫面 | `look`：前鏡頭照片＋costmap 俯視圖，並重新算路線 | 只讀 |
| 錄 bag | `bag start/stop/status`：Mac 透過 SSH 呼叫車上的 `~/nooa_mapping/bagctl.py` | 見下一節 |

## 錄 bag

完全照相機 session 現有的建圖流程（`recordings/20261130_ZED_02b`），細節如下：

- **topic**（設定在 `robot/mapping.yaml`）：
  - `/zed_48131268/zed_node/left/gray/rect/image`、`.../left/gray/rect/camera_info`
  - `/zed_48131268/zed_node/right/gray/rect/image`、`.../right/gray/rect/camera_info`
  - `/tf_static`
- **格式**：`mcap`。
- **存放位置**：`~/workspaces/isaac_ros-dev/recordings/<日期>_ZED_nooa_<時分秒>`。
- **建圖**：錄好之後，在 container 裡跑 `bash /workspaces/isaac_ros-dev/recordings/run_zed_map_C.sh <名稱>`。agent 不會自己跑。
- **實際指令**：`docker exec -u admin <saetest3> ... timeout -s INT -k 30 <max_s> ros2 bag record -s mcap -o ...`。
- **Fast DDS profile**：一定會設 `FASTRTPS_DEFAULT_PROFILES_FILE` 為 64 MB 共享記憶體的 profile。沒設的話，大影像會掉幀（2026-12-01 查到的瓶頸）。
- **資料量**：HD1200 15 fps 大約 69 MB/s，也就是約 4 GB/分鐘。

**一定停得下來**：

1. **開始前**：剩餘空間要至少有「上限＋保留量」（60 + 100 GB），5 個 topic 都要有人在發，也不能已經有另一個錄製在跑。
2. **車上自己會停，不靠 Mac**：
   - `timeout` 到 10 分鐘就送 SIGINT；
   - watchdog 每 2 秒檢查一次，大小超過 60 GB、剩餘空間低於 100 GB、或 Mac 心跳超過 30 秒沒更新，都會停止錄製。
   - 所以就算 Mac 當掉或網路斷掉，車上還是會停。
3. **Mac 端**：`finally`、Ctrl-C / SIGTERM、`atexit` 都會呼叫 stop，而且要等車上回報 `stopped` 才算停了。停止時用 PID 送 SIGINT，讓 mcap 正常收尾；不用 `pkill -f`。
4. **錄製中監控**：bag 每秒長大不到 35 MB，就當作相機掉幀，停止送下一個導航目標。

## 執行

```bash
# 只看它會怎麼做：真的連車（rosbridge）、拍照、抓 costmap、問模型，但不移動、不錄 bag
uv run python -m robot.mapping_agent "繞這個會議室一圈建圖" --dry-run

# 全部在 Mac 上模擬（假 Perceptor + 假 MIC），--scripted 不用模型
uv run python -m robot.mapping_agent "繞會議室一圈" --fake --scripted

# 實車：Jordan 本人在現場同意才可以
uv run python -m robot.mapping_agent "繞會議室一圈建圖" --confirm-on-site [--max-min 10] [--max-gb 60]
```

- 不加 `--dry-run`、`--fake`、`--confirm-on-site` 其中一個，程式會拒絕執行。
- 紀錄：每次執行寫一行 JSON 到 `runs/mapping/<日期>.jsonl`，內容包括每一步、模型決策、每個 waypoint、bag 狀態。照片和俯視圖在 `runs/mapping_images/`。

## 測試

```bash
uv run python -m robot.test.test_mapping_agent     # 約 70 秒，不用 LLM、不用真車
```

`bagctl.py` 在測試裡會真的執行，只是 `docker` / `ros2` / `timeout` 換成 `robot/mapping/fake_car/` 裡的假程式。測試涵蓋：

- **路線**：繞過桌子、不出房間（門開著也一樣）、空間太小時不給路線。
- **bagctl 拒絕開始**：空間不夠、topic 沒在發、名稱重複或不合法、已經在錄。
- **車上 watchdog**：到大小上限、心跳逾時、時間上限都會自己停；錄製程式一開始就失敗時，start 會回報失敗。
- **agent**：
  - 正常情況只問 1 次模型；
  - dry-run 不動、不錄；
  - 不合格的決定被擋；預算不夠被擋；
  - 跳過到不了的點；連續到不了就交回模型；
  - 錄製掉幀時停止前進；
  - 模型掛掉、模型逾時、Ctrl-C 時，錄製一定會停，導航目標也會取消。

## 實車測試前要 Jordan 確認

1. **建圖時 Nav2 和 Perceptor 要在跑**。`run_loop` 和 `move` 需要 Nav2，路線需要 global costmap（nvblox）。
   - 在現有地圖上補錄一個區域（例如缺的那段走廊、會議室），用現在的導航啟動腳本就可以。
   - 完全從零建圖時，現在的腳本需要地圖才能開，要相機 session 另外提供模式。
2. **房間要在 costmap 裡看得到**。
   - 沒建過圖的房間，costmap 只有 nvblox 看過的部分。
   - 先用 `look`，或原地轉一圈讓 nvblox 看清楚，再算路線。也可以先跑 `--dry-run` 看俯視圖。
   - 房間也要在 `perceptor.yaml` 的 `bounds` 裡，`navigate_pose` 才會接受。
3. **錄 bag 會多一個訂閱者**，在 Perceptor 跑的時候多訂閱兩路 2.3 MB 的影像。有 64 MB profile 應該沒問題，但第一次要看速率（`rate_mb_s` 大約 69）。
4. **是否同意每次執行時，把 `bagctl.py` 複製到車上的 `~/nooa_mapping/`**。狀態檔也放在這個資料夾。
5. **上限**：一次 10 分鐘 / 60 GB，錄製時剩餘空間至少保留 100 GB（現在剩約 400 GB）。
6. **Nav2 速度**：建圖時開慢一點比較好，畫面比較不會糊。速度是車上 Nav2 的設定，agent 不改。
7. **topic 清單**目前只有前方 ZED，跟現有建圖流程一樣。等建圖流程支援三相機，再把兩顆側邊相機加進 `mapping.yaml`。
8. **開始錄和移動都要 Jordan 本人在現場同意**，所以實車要加 `--confirm-on-site`。

## 檔案

| 檔案 | 內容 |
|---|---|
| `robot/mapping_agent.py` | agent、harness（validate、預算、紀錄）、CLI |
| `robot/mapping.yaml` | 設定（topic、上限、路線參數、預算） |
| `robot/mapping/loop_planner.py` | costmap → 繞房間一圈的候選路線、俯視圖 |
| `robot/mapping/bagctl.py` | 車上執行的錄 bag 控制（只用標準函式庫，Python 3.10） |
| `robot/mapping/bag.py` | Mac 端：SSH / 本機 / dry-run 三種呼叫方式、心跳、健康檢查 |
| `robot/mapping/fakecar.py`、`robot/mapping/fake_car/` | 假的 MIC（docker / ros2 / timeout） |
| `robot/test/test_mapping_agent.py` | 測試 |

沒有改到 `frontend/`、`robot/agent.py`、`robot/ros2_backend.py`、`robot/perceptor.yaml`。

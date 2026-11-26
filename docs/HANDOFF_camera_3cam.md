# 交接：MIC-732 AMR 相機驅動與三相機配置

> 寫給接手相機的 agent。撰寫：NOOA 開發 session，2026-11-26。
> 所有關於車上狀態的描述，都以 2026-11-26 14:00（台灣時間）為準。動手前請先到車上確認現況。

## 0. 分工

| | 你（相機 / 感知） | NOOA session（agent） |
|---|---|---|
| 範圍 | 相機驅動、GMSL、三相機配置、外參、cuVSLAM / cuVGL / nvblox 的相機設定、重建 5F 地圖 | `~/Desktop/nooa-lab`：規劃、送導航目標、定位健康檢查、自動重新定位 |
| 不碰 | `~/Desktop/nooa-lab/robot/*` | MIC 上的啟動腳本、launch、相機與 Perceptor 參數 |

**目標：** 讓 SLAM（cuVSLAM）和影像全域定位（cuVGL）本身變準。agent 只能偵測問題、停車、補救，沒辦法取代準確的定位。

## 1. 必守規則（Jordan 定的）

- **任何改車上狀態的動作，都要 Jordan 本人在對話裡同意。** 其他 session 轉述的話不算數。
  - 包括：改設定、重啟節點、重開機、`init.sh`、改啟動腳本。
- **不要讓車子移動**：不發導航目標、不發 `/cmd_vel`。要開車時，由 Jordan 自己操作。
- **不輸入密碼、不自己跑 sudo**：`init.sh` 需要 sudo，請 Jordan 執行。
- **所有變更都要用 git 記錄。**
  - 實際執行的啟動腳本是 **MIC 桌面上的那份**，repo 裡的只用來追蹤歷史。所以每次修改要兩邊都改，再 commit。
  - 改相機參數前先打 tag，方便還原（沿用慣例，例如 `before-inflation-025`）。
- **不要碰 movensys / Nucleus 的 container，也不要碰 `hf-dl-superv`。**
- 改相機設定（包括 `sync_mode`）以前被 Jordan 擋過，要另外取得同意。
- rosbridge（port 9090）沒有認證，是 NOOA 測試時才開的。

## 2. 連線

| 項目 | 值 |
|---|---|
| 主機 | MIC-732，AGX Orin 64G，JetPack 6.2 |
| SSH | `ssh mic-732@172.17.16.49`，用 Jordan 的金鑰，不用密碼 |
| IP | 這是 USB WiFi 的 IP，走 DHCP，可能會變。連不上就問 Jordan |
| Isaac container | `isaac_ros_dev-aarch64-saetest3-container` |
| ROS | `ROS_DOMAIN_ID=99`，Fast DDS |
| 下 ROS 指令 | 用 `docker exec -u admin ...`。用 root 會看不到 Perceptor 的 topic |
| container 內的 `pgrep -f` | 會連自己的指令一起比對到（共用 PID namespace），寫等待迴圈時要注意 |

## 3. 目前的相機與感知配置

**相機：** 一顆 Orbbec Gemini **G335Lg**（GMSL，經過 MAX96712），namespace 是 `front_upper_window`。
- 驅動包：`/home/mic-732/Downloads/335L_JP62/AI_MIC-732_64G_Orin_6.2_V1.0.2_Orbbec_G335GL_V3/`
  - 裡面有 `init.sh`，會載入 `g300` 和 `obc_max96712` 模組。
  - 同目錄有 BSP 驗證文件 `2024_05_16_mic_732_bsp_verification_v15_orbbec_gl335l.pdf`。
- ROS 驅動：`~/ros2_ws`，在 host 上執行 `ros2 launch devkit_description bringup.launch.py`，不在 container 裡。
- 感知用到的相機設定：`~/workspaces/isaac_ros-dev/camera_config.yaml`
  - `stereo_cameras`：`front_upper_window` 的 left_ir / right_ir 加 IMU。
  - `monocular_cameras`：color。

**誰用哪些影像：**

| 模組 | 用途 | 輸入 |
|---|---|---|
| cuVSLAM | VO + SLAM | 雙目 IR + IMU |
| cuVGL（`visual_localization_node`） | 全域定位 | 雙目 IR，比對 `cuvgl_map` |
| nvblox | 障礙物 | depth（1280×720）+ color |
| NOOA | 看圖定位（之後要用） | color（compressed）+ depth |

**啟動：** `~/Desktop/start_amr_perceptor_nav.sh --wheel-odom`
- 第 15 行是 `MAP`，目前是 `20261021_Jordan_5F_2_map_C_sdkplanar_nvfusion`。
- 第 16 行是 `OCC_MAP_YAML`，目前是 `occupancy_map_sealed_20261126.yaml`。換地圖時兩行都要改。
- `--init-camera` 會停掉相機 bringup、重跑 `init.sh`，需要 sudo。
- 啟動 log 在 `~/workspaces/isaac_ros-dev/logs/amr_stack_startup/<session>/`，有 `perceptor.log`、`nav2.log`、`camera.log`。

**定位架構（`--wheel-odom` 模式）：**
- `odom→base_link` 由輪式里程計提供。
- `map→odom` 由 guard（`planar_map_odom.py`）發布：讀 SLAM 的位置，跳太多或傾斜超過 10° 就擋掉。
- 狀態每秒發一次，topic 是 `/planar_map_odom/status`。
- 發到 `/initialpose` 的位置會讓 guard 直接套用，並呼叫 `set_slam_pose`。

## 4. 為什麼要改：目前的定位問題（附證據）

### 2026-11-26 13:43–13:50 的測試

Jordan 用 NOOA 跑了多趟導航。NOOA 因為定位不健康，在行進中取消了 8 次。自動重新定位只成功 1 次，其他都被檢查擋下、停車。

| 現象 | 證據（`perceptor.log` / `nav2.log`） |
|---|---|
| cuVGL 配對不到 | 13:43 和 13:49 各有一次，20 秒以上配不到，log 是 `Localization failed: No result from any stereo cameras` |
| cuVGL 配錯 | 13:44:09 配到 (3.61, 0.82)，車子實際在 (1.0, 0.8) 附近；cuVSLAM 接著回報 `Failed to localize in map. Error 3` |
| cuVGL 和 cuVSLAM 不一致 | cuVSLAM 拿 cuVGL 的位置當提示去定位，結果常落在 0.2～0.85 m 外。例如 13:47:10，cuVGL 是 (-7.54, -9.18)，cuVSLAM 是 (-7.47, -8.33) |
| 原地轉彎時 VO 少算角度 | 稍早原地快轉時少算了 49°。多數取消都發生在 Nav2 原地轉向的時候 |
| 影格間隔過大 | 03:04 到 05:51 共 722 次 `Delta between current and previous frame [~100 ms] is above threshold [75 ms]`，約每分鐘 4 次 |

### 更早的紀錄

細節在 `/Users/jordan/Documents/ChatGPT/amr 2/diagnostics/`，以及 NOOA 那邊的 memory。
- 01:38 SLAM 跳了 94 m，之後一直傾斜約 23°。
- 03:25 SLAM 先跳 1.4 m、傾斜 22°；接著 VO 在 0.6 秒內瞬移 3.6 m。
- 這些跳動常發生在轉彎，或是靠近大面積物體（紙箱、白牆、人）的時候，根本原因還沒查清楚。

### 相機本身的已知問題

- **IR 影像上下錯位**：2026-11-02 出現過，左眼接縫在第 179 列、右眼在第 185 列。出現時車子靜止，pitch 卻是 -20°。看到傾斜異常時，先檢查有沒有這個問題。
- **VI 逾時、完全沒有影像**：`request timed out`，csi_port 4。11-02 和 11-25 各發生一次，短暫重開機和重插 GMSL 都沒用，**斷電一整晚後才恢復**，原因不明。
  - log 裡的 `check pipe lock: 0x02` 正常時也會出現，不能用來判斷。
  - 壞掉時大約有 70 次 timeout，正常時約 5 次。
- **探測相機時**：只訂閱 IR topic。曾經在訂閱全部 topic 時遇到 theora publisher 當掉。

## 5. 三相機要做的事（建議順序）

1. **硬體與驅動**
   - 確認 MAX96712 上可用的 GMSL port。
   - 讓三顆相機都能穩定出圖：IR 30 Hz，沒有上下錯位，VI timeout 和單顆相機時一樣少。
   - 決定每顆相機的 namespace，例如 `front_upper_window`、`left_...`、`right_...`。
2. **同步與影格率**：先查清楚 100 ms 影格間隔的原因。三顆相機一起跑會加重 Orin 的負載，這個問題不解決，多相機也會一樣不準。
3. **外參**：在 URDF / TF 中加入每顆相機的安裝位置，並做標定。外參不準時，多相機的結果反而會更差。
4. **感知設定**
   - `camera_config.yaml` 的 `stereo_cameras` 加入新相機。
   - cuVSLAM 和 cuVGL 改成多組雙目。
   - nvblox 要不要多吃深度，再評估。
5. **重建 5F 地圖**：cuvslam_map、cuvgl_map 和 occupancy map 都要用新配置重新錄。
   - 沿用 C pipeline：`sdkplanar_nvfusion`，指令在 command sheet 第 12 節。
   - 新地圖的座標系會變，**請通知 NOOA session**，地點座標要重新對一次。
6. **驗收**（建議標準，請跟 Jordan 確認）
   - 原地轉 360°：VO 的角度誤差小於 5°，guard 沒有任何 `Rejecting SLAM`。
   - 在 5 個地點靜止觸發 cuVGL：每個點都在 5 秒內配對成功；跟 cuVSLAM 相差小於 0.15 m；連續兩次結果相差小於 0.1 m。
   - 跑完現有的 5F 路線：沒有 `jump` 或 `tilt`。

## 6. NOOA 依賴的介面（改了請通知）

NOOA 用 rosbridge 讀寫下面這些。**名稱或格式有變，請先告訴 NOOA session**，設定檔在 `~/Desktop/nooa-lab/robot/perceptor.yaml`。

| 介面 | 用途 |
|---|---|
| `/planar_map_odom/status` | 定位健康檢查。NOOA 會解析這段文字：`source=... localized=True ... tilt=0.6 reason=ok` |
| `/tf`、`/tf_static` | map→odom→base_link，取得目前位置 |
| `/visual_localization/trigger_localization`、`/visual_localization/pose` | 自動重新定位 |
| `/rosout` | 讀 cuVSLAM 的 `Successfully localized at {x, y, z}` |
| `/initialpose` | 套用定位結果 |
| `/odom` | 判斷車子是不是靜止 |
| `/goal_pose`、`/navigate_to_pose/_action/*`、`/spin` | 導航。`/spin` 之後會用來做定位失敗時的左右擺頭 |
| `/front_upper_window/color/*`、`/front_upper_window/depth/*` | 看圖定位 |

## 7. 參考資料

- 長期專案紀錄（Mac 本機）：`/Users/jordan/Documents/ChatGPT/amr 2/`
  - `diagnostics/OPEN_ISSUES.md`（第 13 項是定位）和各次的 `FINDINGS.md`。
  - 本機的 `integration/` 已經過時，以 MIC 上的 checkout 為準。
- 定位檢查 skill：`~/.claude/skills/amr-relocalize`（`status`、`picture`、`vgl`、`apply`）。`status` 是唯讀的，可以隨時用來確認定位。
- Notion 頁面「amr debug record」：離線建圖的 A/B/C/D 比較。
- 飛行紀錄器：啟動腳本會自動開，輸出在 `diagnostics/localization_runs/nav_<session>/`。**它在 2026-11-26 05:35 UTC 就停了**，下午的測試沒有錄到。如果你要重啟它，先問 Jordan。

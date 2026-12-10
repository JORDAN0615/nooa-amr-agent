# 交接：NOOA AMR agent（定位修復）現況

> 給新 session 快速接手。撰寫：2026-11-27。專案：`~/Desktop/nooa-lab`（git，所有變更都要 commit）。
> 回覆使用者一律用繁體中文。

## 1. 這是什麼

用 NOOA 讓 MIC-732 AMR（Isaac Perceptor 3.2、`--wheel-odom`）：
- 聽懂一句話，自己規劃去哪裡，直接送導航目標，不需要人確認；
- **定位壞掉時由 agent 接手修復**，取代原本要人到現場處理的步驟。

分層對應 NV 投影片：
- **System 2**：NOOA agent（規劃路線、決定怎麼修定位）。
- **System 1**：`Ros2Backend` 和技能，確定性程式、自帶安全檢查。
- **System 0**：Nav2 和馬達。

原則：**模型提出建議，確定性程式負責驗證**。模型永遠不能自己指定位置。

## 2. 怎麼跑

```bash
cd ~/Desktop/nooa-lab
uv run python -m robot.agent "去水壺那邊，再回 home"      # ★ 主入口：操作員 agent（一步一步選技能）
uv run python -m robot.agent                              # 連續對話（記得前面的指令），空白行結束
uv run python -m robot.agent --dry-run "去前側走道"        # 只規劃、找物體、算座標，不送導航目標
uv run python -m robot.agent --voice                      # 連續對話＋語音：講完停 0.8 s 自動送出，說「停」中斷
uv run python -m robot.voice                              # 只測語音辨識（講一句印一句，不連車）
uv run python -m robot.object_nav "紙箱"                  # 拍照＋深度算出紙箱座標和停車點（不動）
uv run python -m robot.object_nav --go "紙箱"             # 算完走到紙箱前 0.6 m、面向它（會動）
uv run python -m robot.test.live_detectors "cardboard box" person   # 只看 YOLO / DINO 原始框（不動）
```

- **一定要在 `nooa-lab` 資料夾裡執行**，在家目錄跑會出現 `No module named robot`。
- **前提：車上要開 rosbridge**。Perceptor 或 MIC 重啟後會停掉，要由 Jordan 自己啟動：
  ```bash
  ssh mic-732@172.17.16.49 'docker exec -d -u admin -e ROS_DOMAIN_ID=99 isaac_ros_dev-aarch64-saetest3-container bash -c "source /opt/ros/humble/setup.bash && ros2 launch rosbridge_server rosbridge_websocket_launch.xml port:=9090 > /tmp/rosbridge.log 2>&1"'
  ```
- 測試結束後建議關掉 rosbridge（它沒有認證）：把上面的 launch 換成 `pkill -f rosbridge_websocket`。
- LLM：`.nooa/llm_config.yaml` 的 `deepseek` → `http://172.17.5.206:8080/v1`，模型 `deepseek-v4.1-flash`，支援圖片輸入。

> 2026-12-01 清掉不用的檔案：simple_nav、reloc_once、operator_agent、run_mission（舊入口，主入口是 agent）、
> first_agent / main / test_tasks / vlm_test（早期實驗）、maps/5F 和地圖工具（舊 5F 地圖）。要找回來看 git 紀錄（5550d7b 以前）。
> 下面的表格和內文裡提到它們的地方是歷史紀錄。

## 3. 檔案地圖（`robot/`）

| 檔案 | 內容 |
|---|---|
| `agent.py` | **操作員 agent（主入口，harness）**：`OperatorPlanner`（Predict，每輪選一個 tool）→ `validate()`（必填參數＋各 tool 的 `check_<tool>`＋同一失敗動作最多重試一次）→ `RobotSkills.call()`。`ask_operator`／`finish` 結束一句話；執行中說「停」中斷（`request_stop()`）。`RobotAgent.turns` 記住前面的指令和結束位置。模型掛掉就停（不亂動）。每句話寫進 `runs/agent/YYYYMMDD.jsonl`。設定在 `perceptor.yaml` 的 `operator` |
| `skills/` | **agent 的 skills**（照 NOOA 官方定義：skill = 一個領域的規則＋它的 tools，`nooa.Skill` 子類別，docstring 是規則、`@tool` 方法是 tools）：`navigation.py`（go_to_place、go_to_pose）、`objects.py`（look_for、go_to_object）、`localization.py`（where_am_i、relocalize：交給修復 agent，每句話最多 `operator.max_recoveries_per_request`＝2 次）、`people.py`（list_people、follow_person）。`__init__.py` 自動收集成 tool 表（`CATALOG`），給模型的 `# Skills` 說明、模型回答的欄位都從這裡產生；`RobotSkills` 是共用的執行環境（後端、dry_run、開車時定位壞掉自動修一次再重試）。**加 tool 只要在 skill 類別加一個 `@tool` 方法**，寫法見 `skills/base.py` |
| `simple_nav.py` | 主流程：`NavPlanner`（Predict，把一句話變成地點序列）→ 逐步 `navigate`。定位不健康時呼叫 `agentic_recover`（`agent.enabled: false` 時改用 `recover_localization`），成功就重送同一步 |
| `ros2_backend.py` | rosbridge 客戶端（含 action）；`Ros2Backend`：TF 位置、`navigate`/`navigate_pose`、`spin()`、`shift()`、`snapshot()`；健康檢查 `localization_health()`（guard 狀態、傾斜、累積偏移、cuVGL 背景搜尋、非預期的 cuVGL 結果）；cuVSLAM 定位事件追蹤（`cuvslam_stuck()`、`wait_cuvslam_idle()`） |
| `localization.py` | `LocalizationService`（觸發 cuVGL、套用 `/initialpose`、驗證）、`RelocalizationPolicy`（四道檢查）、`recover_localization`（固定流程）、`scan_for_match` |
| `recovery_agent.py` | **agent 修復**：`RecoveryPlanner`（Predict 迴圈）、`RecoverySession`（技能）、`validate()`、`agentic_recover()` |
| `scan.py` | `FixedScan`（固定順序 +45°/-45°）、`VlmScan`（模型選方向，目前只有 `--advise` 用到） |
| `perceptor.yaml` | 地點、邊界、topics、`localization_health`（含 `vgl_guard`）、`relocalization`（含 `scan`、`agent`、cuVSLAM 時限） |
| `object_nav.py` | **看到東西就走過去**：`ObjectLocator`（模型框物體）→ `Ros2Backend.capture_rgbd()`（彩色＋深度＋CameraInfo＋拍照當下位置，動了就不算）→ 彩色框換算到深度圖（內參不同、左右差 2.4 cm）→ `geometry.py` 算 map 座標 → 檢查（看得到、有深度、0.4–5 m、離地高度合理、在範圍內）→ `navigate_pose`。每次在 `runs/object_images/` 留照片、框和 JSON |
| `geometry.py` | 像素＋深度 → 相機 → 車子 → map → 停車點（純數學） |
| `parking.py` | 物體周圍找停車點：Nav2 global costmap 上車身外框放得下（跟 Smac 一樣只看 lethal＋未知），再用 `/compute_path_to_pose` 確認開得到 |
| `follow_core.py` | **跟隨人的規則**（純 Python，車上節點和假車共用同一份）：目標放在人後方 1 m、太近不前進、跟丟／沒 keepalive／時間到／定位壞／超出範圍就結束 |
| `fake_rosbridge.py` | 假 Perceptor：模擬 cuVGL 搜尋、cuVSLAM 排隊與「被打斷就卡死」、`/spin`、前進／後退、相機（彩色、深度、CameraInfo、`/tf_static`） |
| `test/test_*.py` | `test_relocalization`、`test_scan`、`test_recovery_agent`、`test_cuvslam`、`test_ros2_backend`、`test_geometry`、`test_object_nav`、`test_object_detector`、`test_parking`、`test_follow`、`test_skills`、`test_voice`、`test_agent`，全部通過。6 組合計約 5～6 分鐘，只改一部分時只跑相關的那組 |

## 4. 定位修復怎麼運作

**觸發時機**（只在定位不健康時）：任務開始時、每一步送目標前、行進中每 0.5 秒（會先取消目標、停車）。

不健康的條件：
- guard 的 reason 不是 `ok`/`localized`/`settled`；
- `settling` 超過 8 秒；
- 傾斜超過 10°；
- 5 秒內累積偏移超過 0.7 m 或 15°；
- 狀態訊息超過 3 秒沒更新；
- cuVGL 在背景搜尋；
- 收到不是我們要求的 cuVGL 結果。

**`agentic_recover` 的流程**：
1. 準備：檢查預算（每小時 2 次）、cuVSLAM 有沒有卡住、取消目標、等靜止、凍結可信錨點。
2. 第 0 步固定：`relocalize_here`，不呼叫模型。
3. 迴圈，最多 6 步、180 秒：拍照，把 `Observation`（問題、試過什麼、結果、被擋的方向、剩餘預算）交給模型；模型回傳 `RecoveryAction`；先用 `validate()` 檢查，不合格就退回給模型並說明原因。
   - 可選的技能：`relocalize_here`、`wait_for_vgl`、`turn_and_try`（30°／45°／90°）、`shift_and_try`（0.2／0.3 m，累計最多 0.5 m）、`scan_fixed`、`ask_human`。
4. 每個技能都呼叫 `_try()`：觸發 cuVGL ×2，跑四道檢查（靜止、兩次一致、cuVGL 和 cuVSLAM 一致、跟推算位置比合理）；全過才套用並觀察驗證，沒過就還原成推算位置。
5. 模型掛掉、逾時（40 秒）或連續 2 次不合格 → 改用 `scan_fixed`；cuVSLAM 卡住或預算用完 → 交給人。

## 5. 重要發現（都有程式對應）

- **cuVGL 沒有「停止」**：topic 和 service 觸發都只會開始搜尋，配對成功才停（`visual_global_localization_node.cpp`）。放棄等待後，它可能在行駛中配對成功、直接移動 SLAM（2026-11-26 13:44、13:49 都發生過）。
  - 對策：讀 `/diagnostics` 的 `trigger_next_localization`，它還在搜尋就不准開車。
  - 長遠解法（做法 B）：在 cuVGL 加一個 stop service，要改 Perceptor，需要 Jordan 同意。
- **只採用靜止後拍的影像**：比對 cuVGL pose 的 `header.stamp` 和車子開始靜止時的 `/odom` stamp。
- **cuVSLAM 收到提示後，定位沒有逾時，而且一次只處理一個**（`CallbackInitialPose` 裡用 `future.get()`）。定位途中被 `set_slam_pose`（我們的 `/initialpose`）打斷，2 次都失敗或卡死；其他 20 次沒被打斷的有 19 次成功，耗時 0.5～2 秒（最慢 14.5 秒）。
  - 對策：cuVSLAM 定位中絕不送 `/initialpose`；等它的結果最多 20 秒；超過 30 秒，或收到提示 5 秒內沒開始定位，就判定卡住 → 交給人並提示重啟 Perceptor。
- **rosbridge 的 `queue_length: 1` 會丟掉同一瞬間的多則訊息**：`/rosout` 已改成 100，這個 bug 讓 cuVSLAM 被誤判為卡住。
- **鏡頭對著紙箱時，cuVSLAM 會定位錯**：19.6 秒才完成，結果差 2.5 m、z = 0.77 m。檢查有擋下來，屬於感知層的問題。
- **原地轉向會多轉約 20～25%**（要求 30°，實際 36°；要求 45°，實際 57°）。程式用輪式里程計量實際的朝向。後退要求 0.2 m，實際 0.23 m。
- **deepseek 決策時間通常 8～20 秒，偶爾 168 秒或回 502**（JSON 格式錯誤後的重試）。已加上 40 秒逾時。
- **rosbridge 2.0.1 執行 action 時會卡住主執行緒**（`send_action_goals_in_new_thread=False`）。實測轉向時沒有影響。

## 6. 真車驗證狀態（截至 2026-11-27）

- ✅ 讀狀態、Nav2 `/spin`、`/backup`、拍照 + 模型決策（模型能避開紙箱、選特徵多的方向）、第 0 步原地重試成功。
- ✅ 2026-11-26 的第一次自動重新定位（`reloc_once`，happy path）。
- ⚠️ **agent 接手後成功修復的完整情境，還沒在真車上成功過**：兩次對著紙箱測試，一次被 cuVSLAM 卡死擋住（已修），一次被 rosout 漏收擋住（已修）。下一步是對著紙箱再測一次。
- 最新 commit：`e1e8452`。

## 6b. 走到物體前（object_nav，2026-11-27 新增）

- 假 Perceptor 上全部通過；規劃器（deepseek）能把「走到紙箱前面，再回 home」變成 `[{object: cardboard box}, {place: home}]`。
- ⚠️ **還沒在真車上跑過**。第一次先用不加 `--go` 的版本，看 `runs/object_images/*_box.jpg` 和 JSON 的座標對不對，再加 `--go`。
- 真車上待確認：深度圖 encoding（程式支援 16UC1／32FC1）、經 WiFi 抓一張深度圖要多久（`capture_timeout_s: 8`）、`/tf_static` 有沒有相機 frame（沒有就用 `camera.color_mount`／`depth_mount`）。
- 目前只看前鏡頭當下的畫面；看不到就直接回報，不會自己轉頭找。
- 2026-12-08 起三顆相機：前、左、右三顆都拍（彩色＋深度）、都偵測；一顆一顆拍，拍下一顆時同時偵測上一顆。前方有候選就用前方，沒有才用左右分數最高的。每顆只偵測一次，用那顆自己的深度和安裝位置算座標，之後停車點、導航跟前方一樣。不三顆同時拍：三張 1920x1200 深度圖同時經 WiFi 傳會把 TF 擠住 2 s 以上，拍照檢查過不了，也沒有比較快。安裝位置：`/tf_static` 經 rosbridge 收不到（只轉第一則 latched），用 perceptor.yaml 的 `color_mount`（左右有朝向 ±90°）。只用 VLM 的備用模式、預設相機是 Orbbec 時仍只看一顆。正後方看不到、不會自己轉頭。測試：`robot.test.test_object_cameras`；真車唯讀實測：左相機找到牆上插座（左邊 0.78 m），前／左重疊的椅子位置差約 0.2 m。

### 停車點要放得下、開得到（2026-11-27）

- **問題**：桌上的黃色杯子，舊做法「正前方 0.6 m」把停車點放在桌子邊上（離障礙物 5 cm）。planner_server 每 5 s 說一次 `failed to create plan`，Nav2 一直重試，車子 43 s 一動不動後逾時。
- **現在**（`robot/parking.py`，設定 `object_nav.parking`）：以物體為圓心 0.6～1.5 m 一圈一圈取候選點（車頭朝物體，靠車子那一側優先）→ 在 `/global_costmap/costmap`（靜態地圖＋nvblox）上檢查車身外框＋5 cm 不碰 lethal、不碰未知 → 最多 4 個點請 `/compute_path_to_pose` 只算不開 → 第一個算得出路的就是停車點。都不行就回報「找到了，但附近沒地方停」，不送目標。拿不到 costmap 也不送。
- **不能用 inscribed（99）當撞**：車上 inflation 0.25 m，走道扣掉那一圈只剩 0.4～0.7 m，車寬 0.65 m 會哪裡都停不下。用真的 costmap 驗過：杯子那次最近能停在 1.40 m（走道上），規劃器兩個候選都算得出路。
- **提早停**：導航中 `/rosout` 的 planner_server 連續 3 次說找不到路、車子也沒離開起點 → 取消、回報規劃器的原因，同一點不再送（`nav_abort_after_plan_failures`）。
- 測試：`uv run python -m robot.test.test_parking`

### 框物體改用偵測模型（2026-11-27）

- **原因**：deepseek 直接回答框座標很不準（真車照片：遠處水壺框到下方 80 px 的地板，近的回答找不到）。
- **現在**：`object_nav.detector.enabled: true` → `DetectorLocator`：sky（172.17.5.205:8095）上的 Grounding DINO tiny 服務（`detector/detect_server.py`）列候選框 → 丟掉標籤不對、框太大、沒深度、距離／高度不合理、說「地上的」卻離地 > 0.5 m 的 → 剩下的每次都請 VLM 審核員（`CandidateChecker`）看編號圖＋每個框的放大圖，逐項比對種類、顏色、數量、左右，全部符合才用（2026-12-10 起；DINO 分不清顏色，紅椅子曾被當成紫色）。英文描述自己拆位置詞（不給 DINO，否則它會框整片地板）；中文才花一次模型呼叫翻譯。偵測服務連不到 → 清楚的錯誤；把 `enabled` 關掉就回到只用 VLM。
- **兩張真車照片的比較**（`vlm_test/dino_eval.py`、`vlm_test/nanoowl_eval.py`，結果圖在 `runs/object_images/*_dino.jpg`）：

  | | 近的水壺 | 遠的水壺（十幾 px） | 每張 |
  |---|---|---|---|
  | deepseek | 說找不到 | 框到地板 | 8～20 s |
  | Grounding DINO tiny/base | 每次都框到，差 1～2 px | 6 次中 5 次框到；但分數最高的常是地板或手臂白色圓筒 → 靠篩選 | 0.13～0.2 s（sky，共用 GPU） |
  | NanoOWL（OWL-ViT B/32 + TensorRT） | 框到但分數 0.025（幾乎是雜訊） | 沒框到 | 4～11 ms |

- **sky 上的東西**：`~/nooa_detect/`（獨立 uv venv：torch 2.11 cu130、transformers 4.57、TensorRT 10.15、NanoOWL、torch2trt）。DINO 服務用 `nohup` 跑在 GPU 0，log 在 `~/nooa_detect/detect_server.log`；sky 重開後要重啟：
  ```bash
  ssh sky 'cd ~/nooa_detect && MODEL=IDEA-Research/grounding-dino-tiny PORT=8095 CUDA_VISIBLE_DEVICES=0 nohup .venv/bin/python detect_server.py > detect_server.log 2>&1 &'
  ```
  sky 是共用機器（GPU 常被別人用到 75～95%），只碰 `~/nooa_detect/`。
- **`capture_rgbd` 現在也存深度**（`*_depth.bin` + `*_rgbd.json`），`object_nav.load_capture()` 讀回來可以離線重跑。今天那兩張沒有深度，之後的都有。
- **已搬到 AMR（2026-11-27）**：獨立 container `nooa-detector`（用 Perceptor 的 image `isaac_ros_dev-aarch64-saetest3`，GPU、host network；**沒碰 Perceptor container**）。套件裝在車上 `~/nooa_detect/pylib`（transformers 4.57.3、tokenizers 0.22.1、huggingface_hub 0.36.2，torch 用 image 內建 2.5），模型快取在 `~/nooa_detect/hf`。實測 Orin 每張約 1.2 s（第一次 3.3 s），框跟 sky 一樣；連跑 12 張 cuVSLAM「影格間隔過大」警告沒有增加。container 是 `--restart no`，車子重開後要重啟（需 Jordan 同意）：
  ```bash
  ssh mic-732@172.17.16.49 'docker start nooa-detector && docker exec -d nooa-detector bash -c "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODEL=IDEA-Research/grounding-dino-tiny PORT=8095 python3 detect_server.py > /work/detect_server.log 2>&1"'
  ```
  移除：`docker rm -f nooa-detector && rm -rf ~/nooa_detect`。之後可以試 fp16 或 TensorRT 加速。
- **原本的計畫（搬到 AMR）**：同一個 `detect_server.py` 跑在 Perceptor image 另開的 container（不動 Perceptor container），`detector.url` 改成車子；要在 Orin 上量延遲和 cuVSLAM 有沒有受影響。NanoOWL 在 Jetson 上可以直接用它自己的 build 指令（有 trtexec）；若要再試，用 patch16 版本對小東西比較好。每一步要 Jordan 本人同意。
- **連續跟隨（之後）**：要做成車上的 ROS 2 node（偵測 → 追蹤 → 用影像時間戳查 TF → 平滑 → Nav2 跟隨模式的目標更新），不能從 Mac 經 WiFi 做。

## 6c. 操作員 agent（2026-11-27）

- Jordan 的目標：一個 agent 當「使用工具的人」，人用自然語言下指令，agent 判斷要做什麼、呼叫 simple_nav／object_nav 這類技能。決策迴圈先用「一步一步選技能」（跟修復 agent 同一套，好檢查、好除錯）；CodeAct 之後再拿來比。
- 假環境測試 `test_agent` 全部通過；用真 deepseek 在假車上：「先去 A 貨架，再走到地上的水壺前面」→ go_to_place → go_to_object → finish（12.8 s）；「去廚房」→ 問人；「附近有水壺嗎？不要動」→ look_for → finish。每步決策約 4～8 s，偶爾 40 s 以上。
- ⚠️ 還沒在真車上跑過。建議第一次用 `--dry-run`。
- `operator_agent.py`（CodeAct、含手臂工具、接假後端）是舊雛形，之後比較 CodeAct 時再用。

### 行為規則 AGENT.md（2026-11-27）

- **`robot/AGENT.md`**：跨領域的行為規則（不確定就問、不要動、照順序、回報方式）；各領域的規則（「走回來」回哪裡、找東西怎麼描述、跟隨人）在 `robot/skills/*.py` 的 docstring，跟 AGENT.md 一起交給模型（2026-11-29 拆分）。每句話都重讀、交給規劃模型，**改 md 不用改程式**。安全規則仍在程式（`validate()`、後端），md 只是讓模型知道。
- 起因：「再次走到藍色水壺旁邊後 再走回來」第 2 步逾時。206 的 `/metrics` 顯示那次輸出 6295 token、78 s（正常 100～400 token）；NOOA viewer（localhost:5001 的 `/api/trace?session_id=...`）看到模型的思考內容 2.3 萬字都在糾結「走回來是回哪裡」——因為給它的資訊裡沒有「這句話開始時的位置」，最後還選了錯的位置（上一句的結束點，差 0.47 m）。
- 修正：harness 每句話開始時記下位置（`request_start`）放進 Observation；`go_to_pose` 的座標必須是 `request_start`、`earlier_turns[i].ended_at`（5 cm 內）或操作員親口說的數字，否則執行前擋下；每一步記 `decide_s`；jsonl 記 AGENT.md 版本（`rules` 雜湊）。
- **改完 AGENT.md 就跑檢查清單**：`uv run python -m robot.test.eval_agent_rules`（真 deepseek、假車，8 條常用指令，結果在 `runs/agent_eval/`）。第一版 8/8 通過，每步最久 5.6 s；「走到水壺再走回來」12.9 s。
- 查模型為什麼慢：206 的 `http://172.17.5.206:8080/metrics`（最近 12 個請求的 token 數、耗時），本機 NOOA viewer 的 trace 有每次的思考內容和輸出。

## 6d. 跟隨人（2026-11-29，Mac 端完成，還沒上車）

- Demo：Foxglove 上看到車上追蹤器標的「1 號、2 號」，跟 agent 說「跟著 1 號」，車子一直跟著那個人，說「停」就停。
- **分工**：看（偵測 person、BoT-SORT 編號、深度轉 3D）用現成的 **yolo_ros 4.7.1（Python 版）**，`target_frame=base_link`；
  動（選人、map 座標、Nav2 跟隨行為樹、安全規則）全部自己寫。不用新版 C++ yolo_ros（Jetson 要自己編 ONNX Runtime）。
- **車上**（`car/nooa_follow/`，未部署）：`person_follower_node.py` 把 base_link 位置用**影像時間戳**轉到 map
  （yolo_ros 查 TF 用最新時間，轉彎時會偏），用 `follow_core.py` 決定目標，送一次 NavigateToPose
  （`behavior_tree=follow_person_v2.xml`，GoalUpdater 讀 `/goal_update`），之後只更新目標；結束就取消、解除 `/speed_limit`。
  上車步驟和要確認的事在 `car/nooa_follow/README.md`。
- **Mac ↔ 車上**：`/follow_person/{cmd,status,people}`，都是 JSON `std_msgs/String`（rosbridge 不用裝 yolo_msgs）。
  Mac 每秒送 keepalive，車上 3 s 沒收到就自己停（agent 當掉、WiFi 斷了也會停）。
- **agent**：`list_people`（不動）、`follow_person(person_id, minutes?)`（會動，上限 `follow.max_minutes`）；
  AGENT.md 加「跟隨人」規則（沒說編號、看到不只一個人 → 問）。互動模式執行中輸入「停」可以中斷任何技能
  （`RobotAgent.request_stop()`；Nav2 目標或跟隨都會取消）。
- 測試：`uv run python -m robot.test.test_follow`（規則＋假車上節點＋說停／Ctrl-C／定位壞／節點沒回應）；
  `eval_agent_rules` 第 9–11 條是跟隨的指令。

## 6e. 語音輸入（2026-11-29）

- `robot/voice.py`：Mac 麥克風 → webrtcvad 每 30 ms 判斷有沒有人講話 → 講完連續安靜 `silence_s`（0.8 s）就切成一句
  → mlx-whisper（`whisper-large-v3-turbo`，在 Mac GPU 上跑，聲音不送外部）→ 清理後放進互動模式的同一個 queue，跟打字一樣。
  做法同 OpenAI Realtime server_vad（預設 500 ms）、LiveKit、NVIDIA NeMo Voice Agent（Pipecat＋Silero VAD）。
- 清理：濾掉 Whisper 在雜音上的幻覺（「謝謝觀看」「字幕…」）和重複，「一號」→「1號」。
  **Whisper 提示詞不要放指令範例**：實測它會把範例接在結果後面甚至一直重複。
- 「停」：`agent.is_stop()` 容許標點、重複、簡體（「停！停。」「停下来」）。
- 設定在 `perceptor.yaml` 的 `voice:`。測試：`uv run python -m robot.test.test_voice [--e2e]`（`--e2e` 用 macOS `say` 合成中文實際辨識）。
- 還沒用真人聲音在現場（有馬達聲）測過；吵的話把 `vad_mode` 調 3、`min_rms` 調高。

## 6f. 看畫面（look，2026-11-29）

- `robot/skills/vision.py` 的 `look()`（不動）：拍前鏡頭，照片**只附在下一步**給規劃模型自己看（2026-12-08 起預設三顆一起拍，拼成「左｜前｜右」一張；`camera=front/left/right` 只拍一顆）
  （不另外問一個 VLM：規劃模型看得懂圖、也知道整段對話在做什麼）。「前面有什麼」「紙箱開著嗎」→ look → finish。
- 要知道物體**在哪裡**或要走過去，還是用 `look_for` / `go_to_object`（有深度、算座標）；look 不給位置。
- **坑**：NOOA Predict 只把「單一 `Image` 參數」或 `*images` 附成圖片，**放在 list 裡的不會附**（模型看不到也不會報錯）。
  所以 `OperatorPlanner.next_action(rules, observation, *images)`。
- `look` 先用 PIL 檢查照片讀得了才附；讀不了就回報錯誤給 agent（壞照片會讓模型伺服器整個拒絕，整句話停掉）。
- **沒有「拍照＋量距離」的固定 tool**：「前面那個人離你多遠？穿什麼？」agent 自己組合 `list_people`（追蹤器距離）＋`look`；
  「右邊紙箱離多遠？開著嗎？」自己組合 `look_for`（深度）＋`look`。真模型各跑 5 次都這樣組合。
- 測試：`test_agent` 2c（照片只附一步、不動、壞照片回報錯誤）；`eval_agent_rules` 12–15 用真車拍的照片
  `robot/test/data/front_view.jpg`（假車前鏡頭一律是這張）。

## 6g. 換成 ZED X 相機（2026-11-30）

- `perceptor.yaml`：`camera_profile`（預設 `zed_front`）＋ `camera_profiles`（`zed_front`、`orbbec_front`）；
  也可以用環境變數 `NOOA_CAMERA` 換。`Ros2Backend` 載入時用 `select_camera()` 把選到的放進 `cfg["camera"]`。
- 前方 ZED X 是 `zed_48131268`：彩色用 `rgb/color/rect/image/compressed`（約 0.76 MB／張），深度用
  `depth/depth_registered/compressedDepth`（1920x1200 32FC1 原始約 9 MB → 壓縮約 2.3 MB），彩色和深度同一個 frame。
- `decode_compressed_depth()`：image_transport compressedDepth（12 bytes 標頭＋16-bit PNG；32FC1 是量化的 1/深度，
  深度 = A / (q − B)，q = 0 → NaN）。真車一張解碼約 60 ms、96% 像素有值；假車也發 ZED 的 topic（`encode_compressed_depth`）。
- **定位相機要跟建圖相機一樣**：cuVGL 地圖記的是建圖那顆相機的畫面。2D 地圖、nvblox、look / look_for、YOLO 用哪顆相機都可以。
- 測試：`test_object_nav` 第 8 條（ZED、有破洞的壓縮深度）；其他條固定用 `orbbec_front`（測兩顆鏡頭沒對齊的換算）。
- **2026-12-01 實車（ZED 地圖 `20261130_ZED_02b`，Jordan 在現場同意）**：
  - 不動車：snapshot 0.7 s、彩色＋深度 1.5 s、look 描述對、look_for 量紙箱／椅子 1.2～1.7 m、偵測器在 sky 約 0.2 s。
    look_for 第一次把「右邊的紙箱」挑成左邊的（候選編號字太小、沒寫左右）→ 修好後左右都對。
  - 地點換算到 ZED 地圖（`maps/align_maps.py`）；dry-run 現在真的檢查車身（costmap）和 Nav2 路線。rear_aisle 原本 −175°
    車身碰牆，改 90°。
  - **會動車**：`go_to_object` 紙箱 → 停在規劃點 12 cm 內、面向紙箱（16 s）。`go_to_place` rear_aisle → home 都到（36 s）。
    第一次開 rear_aisle 時 drift 檢查觸發（map→odom 5 s 內 0.35 m / 16°）停車；agent `relocalize` 的 cuVGL 兩次都跟原位置差
    1 cm（位置其實是對的，是 SLAM 中途自己修正），之後重開就到了。
  - 還沒測：office / front_aisle / manager（遠）、走到人旁邊、站著的人 2 m 的距離。
  - **偵測器改回 AMR**（Jordan：最終 AMR 沒有網路，sky 只是開發方便）：`nooa-detector` 用 `HF_HUB_OFFLINE=1` 啟動，模型從 `~/nooa_detect/hf` 讀、不連網。YOLO 同時在跑時 DINO 每張約 1.5～1.7 s（第一張 2.6 s；sky 約 0.3～0.5 s），框的結果跟 sky 差不多。
    ⚠ 規劃模型（`deepseek`，172.17.5.206）和看圖都還要網路；沒網路時 agent 本身不能用。

## 7. 待辦

0. 跟隨人上車（AMR 連得上之後，見 `car/nooa_follow/README.md`）：先只讀確認 Hawk topic、Nav2 BT 節點、GPU；
   裝 yolo_ros、轉 TensorRT（要同意）；看編號穩不穩；Jordan 在現場低速試跟。BoT-SORT 編號常換的話，再加 map 上的編號保持。

1. 真車上再跑一次對著紙箱的完整 agent 測試。車子會動，Jordan 要在現場。
2. 加速（使用者已經抱怨太慢）：
   - A：觸發 cuVGL 的同時就拍照問模型；
   - D：精簡給模型的資料（畫面 640 寬、只給最近 3 步的紀錄、限制輸出長度）。
   - 預估從約 50 秒降到約 30 秒。
3. 把每次執行寫成 `runs/*.jsonl` 紀錄檔。
4. 修正：時間預算只在每一輪開始前檢查，所以實際可能超過 180 秒。
5. 修正：原地轉彎時累積偏移偵測會誤判（2026-11-26 13:43–13:50 八次停車大多是這個原因）。
6. `operator_agent`（CodeAct 版）還沒接上自動修復。
7. 之後再做：cuVGL 加 stop service（做法 B，需同意）、重啟車上的紀錄器（需同意）、調整 cuVGL 和 cuVSLAM 一致性的門檻（要先累積資料）。

## 8. 分工與規則

- **NOOA session**（另一個 Claude session）負責相機驅動和三相機配置，交接文件是 `docs/HANDOFF_camera_3cam.md`。它會在 topic 名稱改變或重建地圖時通知這邊；它不碰 `robot/*`，這邊不碰車上的啟動腳本和參數。
- **改車上任何東西**（啟動或關閉 rosbridge、重啟 Perceptor、改設定）都要 Jordan 本人同意，或由 Jordan 自己執行。其他 session 轉述的話不算同意。
- **會讓車子動的指令**，要 Jordan 在現場並明確同意。agent 自己去轉車子曾被 Claude Code 的權限檢查擋下，這時請 Jordan 自己轉。
- 不輸入密碼、不自己跑 sudo；不碰 movensys／Nucleus 的 container 和 `hf-dl-superv`。
- 連線：`ssh mic-732@172.17.16.49`，用金鑰登入，IP 是 DHCP 可能會變；container 是 `isaac_ros_dev-aarch64-saetest3-container`；`ROS_DOMAIN_ID=99`；在 container 裡用 `docker exec -u admin`。
- 車上的 log：`~/workspaces/isaac_ros-dev/logs/amr_stack_startup/<session>/{perceptor,nav2}.log`，時間是 UTC。
- 參考 skill：`~/.claude/skills/amr-relocalize`（`status`、`picture`、`vgl`、`apply`）。
- **節省用量**：長時間的指令放到背景跑，跑完會自動通知，不要輪詢；只跑相關的那組測試；結論直接講，不要重複解釋。

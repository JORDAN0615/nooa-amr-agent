# NOOA AMR Agent

用一句話指揮倉儲 AMR：**「走到紙箱前面」「跟著我」「去後面的走道再回家」「前面有什麼？不要動」**。

這個專案用 NOOA agent 框架，控制一台 MIC-732 AMR（NVIDIA Isaac Perceptor 3.2、Nav2、ZED X 相機）。
agent 只負責「決定做什麼」，所有會動車的事都經過確定性程式的安全檢查：

> **模型提出，程式驗證。** 模型永遠不能自己指定位置、繞過檢查或直接控制馬達。

---

## Demo 影片

**巡檢任務**：在 NOOA AMR Console 輸入「執行巡檢任務」，agent 選了 `patrol` 技能，自己開完巡檢路線、在每一站拍照，最後回家。左邊是前方 ZED X 的即時畫面和 YOLO 框，右邊是對話和 agent 每一步的決策（3 倍速、5 fps 預覽，完整影片在下面）：

![NOOA 巡檢任務：agent 執行 patrol 技能](docs/media/demo_patrol.gif)

| 影片（H.264，瀏覽器可以直接播） | 內容 |
|---|---|
| [demo_patrol.mp4](docs/media/demo_patrol.mp4)（16 MB，3 分 24 秒） | **巡檢任務**：「執行巡檢任務」→ `patrol` 技能開完整條路線、每站拍照、回家 |
| [demo_2f.mp4](docs/media/demo_2f.mp4)（13 MB，1 分 42 秒） | 2F 多段導航：「開到 205 再開回家」→ 拆成兩步 `go_to_place` |
| [demo_yolo.mp4](docs/media/demo_yolo.mp4)（1 MB，10 秒） | 「你離盆栽多遠」：YOLO 看到盆栽；定位不健康時先 `relocalize` |
| [demo_side_by_side.mp4](docs/media/demo_side_by_side.mp4)（4 MB） | 終端機和實車畫面並排同步（[原始檔](DEMO%20VIDEO/NOOA_Agent_side_by_side_synced.mp4)） |
| [demo_amr.mp4](docs/media/demo_amr.mp4)（9 MB） | 實車：agent 控制 AMR 導航、找物體（[原始 MOV，HEVC](DEMO%20VIDEO/NOOA%20Agent%20control%20AMR%20DEMO.MOV)） |
| [demo_terminal.mp4](docs/media/demo_terminal.mp4)（1 MB） | 終端機：下指令、agent 選技能、回報結果（[原始 mov](DEMO%20VIDEO/NOOA%20Agent%20Demo.mov)） |

（GitHub 不會在 README 裡播放 repo 裡的影片檔，所以上面放 GIF 預覽；點 mp4 連結再按 “View raw” 就能在瀏覽器播放。
原始的 `.MOV` 是 HEVC 編碼，很多瀏覽器播不了，請下載後播放。新的三支影片的原始錄影太大（最大 738 MB），只放壓縮版。）

---

## 核心架構

![agent 架構](docs/img/agent_architecture.png)

對應 NVIDIA 的 System 2／1／0 分層：

| 層 | 是什麼 | 在哪裡 |
|---|---|---|
| **System 2**（想） | 操作員 agent：每一步看「指令＋目前狀況＋上一步結果」，從技能清單選一個 tool。規則寫在 `AGENT.md` 和每個 skill 的說明裡 | `robot/agent.py`、`robot/skills/` |
| **Harness**（管） | 確定性程式：參數驗證、「不要動」時禁止會動的 tool、同一失敗最多重試一次、步數上限、每句話寫 JSONL 紀錄、執行中說「停」可以中斷 | `robot/agent.py` |
| **System 1**（做） | 技能的實作，每個都自帶安全檢查：定位健康、地圖範圍、停車點車身放得下、Nav2 算得出路、逾時與提早停止 | `robot/ros2_backend.py`、`robot/object_nav.py`、`robot/parking.py` |
| **System 0**（動） | 車上的 Isaac Perceptor（cuVSLAM、cuVGL、nvblox）、Nav2、ZED X、YOLO 跟隨節點 | 車上（`car/nooa_follow/`） |

### 技能與工具

| skill | tool | 會動車 | 做什麼 |
|---|---|---|---|
| navigation | `go_to_place` | ✓ | 開到有名字的地點（home、office、後側走道…） |
| | `go_to_pose` | ✓ | 開到座標（只接受操作員說的數字或記錄過的位置，模型不能自己編） |
| objects | `look_for` | | 找東西、量距離：Grounding DINO 框候選 → 規則＋ZED 深度篩選 → 剩多個才請 VLM 挑 |
| | `go_to_object` | ✓ | 走到東西前面 0.6 m、面向它（停車點要車身放得下、Nav2 算得出路） |
| vision | `look` | | 拍前鏡頭給規劃模型自己看（「前面有什麼」「門有沒有關」） |
| localization | `where_am_i` | | 目前位置和定位狀態 |
| | `relocalize` | ✓ | 交給修復 agent（見下方） |
| people | `list_people` | | 車上 YOLO 看到的人：編號、距離、方向 |
| | `follow_person` | ✓ | 跟著某個人（「走到人旁邊」是 `go_to_object person`，不是跟隨） |

加一個 tool 只要在 skill 類別加一個 `@tool` 方法，給模型的說明和回答欄位會自動產生（`robot/skills/base.py`）。

### 跟隨人（車上執行）

```
ZED X 彩色 ──▶ yolo_ros（YOLOv8n TensorRT FP16 ＋ BoT-SORT 編號，約 14 Hz）
ZED X 深度 ──▶ person_follower：只取框裡「腳」那塊的深度 → base_link → map
                 follow_core：跟在人後方 1 m；人不見了開到他最後出現的地方（轉角後面）找，
                 追蹤器換編號就用位置接回；跟丟、定位壞、時間到、說停 → 停
            ──▶ Nav2 跟隨行為樹（GoalUpdater，每秒重新規劃 5 次；跟隨時速度上限 0.7 m/s，結束還原 0.35）
```

鏡頭在膝蓋高度，人近的時候只看得到腳，所以距離只用腳那塊的深度算（實測站著不動時讀數穩定在 ±4 cm 內）。
人的位置延遲約 0.3 s（原本用 yolo_ros 的 3D 節點是 0.8 s）。部署和回到上一版：`car/nooa_follow/deploy.sh <git 版本>`。

### 定位壞掉時：修復 agent

定位不健康（SLAM 跳掉、跟輪子對不上）時，修復 agent 代替人到現場處理：
原地用 cuVGL（影像全域定位）再試 → 轉向或前後移動換個視角 → 四道檢查（車子靜止、兩次結果一致、cuVGL 與 cuVSLAM 一致、
跟輪子推算的位置差不多）都過才套用 → 不行就停車交給人，附上候選位置。
cuVGL 自己很一致、卻跟推算位置差超過 3 m 時，程式分不出誰錯，會直接停下來請人看對照圖選。每次修復都寫進 `runs/recovery/*.jsonl`。

---

## 環境

| | |
|---|---|
| 機器人 | MIC-732（Jetson Orin）＋ Isaac Perceptor 3.2（`--wheel-odom`）、Nav2（MPPI） |
| 相機 | 3 顆 ZED X；前方那顆用來建圖、定位、偵測（1920×1200、15 fps、NEURAL_LIGHT 深度） |
| 規劃模型 | DeepSeek（OpenAI 相容 API，支援圖片），設定在 `.nooa/llm_config.yaml` |
| 物體偵測 | Grounding DINO tiny（車上 `nooa-detector` container，離線） |
| 人的偵測 | yolo_ros 4.7.1 ＋ YOLOv8n TensorRT（車上 `nooa-follow` container） |
| 連線 | Mac 上的 agent 經 rosbridge（WebSocket）連車子 |
| 語音（選用） | webrtcvad 斷句 ＋ mlx-whisper large-v3-turbo |

## 怎麼跑

```bash
uv sync
uv run python -m frontend.server --dry-run      # 網頁 UI：http://127.0.0.1:8765（對話、相機、YOLO／DINO 框、執行過程；見 frontend/README.md）
uv run python -m robot.agent                       # 互動模式：一直下指令，空白行結束；執行中說「停」中斷
uv run python -m robot.agent "走到紙箱前面再回家"    # 只執行一句
uv run python -m robot.agent --dry-run "去後面的走道" # 只規劃、檢查，不動車
uv run python -m robot.agent --voice                # 加語音輸入（講完停 0.8 s 自動送出）
uv run python -m robot.test.live_detectors "cardboard box" person   # 只看偵測模型的原始輸出（不動車）
```

前提：車上要開 rosbridge；跟隨人要開車上的 yolo_ros 和 person_follower（`car/nooa_follow/README.md`）。

## 測試

全部在 Mac 上用假的 Perceptor（`robot/fake_rosbridge.py`）跑，不需要真車：

```bash
uv run python -m robot.test.test_agent            # 操作員 agent（harness、規則、dry-run、停）
uv run python -m robot.test.test_skills           # skill → tool 表、給模型的說明
uv run python -m robot.test.test_object_nav       # 看到東西就走過去（深度、座標換算、停車點）
uv run python -m robot.test.test_follow           # 跟隨（轉彎找人、換編號、腳的深度、安全停止）
uv run python -m robot.test.test_recovery_agent   # 修復 agent（各種失敗情況、交給人）
uv run python -m robot.test.test_relocalization   # 定位健康與自動重新定位
uv run python -m robot.test.eval_agent_rules      # 用真的模型跑 16 句指令，檢查選的 tool 對不對
```

## 檔案

```
robot/
  agent.py              操作員 agent（主入口、harness）
  skills/               navigation / objects / vision / localization / people
  ros2_backend.py       rosbridge 客戶端、導航、定位健康檢查、相機
  object_nav.py         找物體、量位置；parking.py 停車點
  localization.py       cuVGL、套用位置、四道檢查
  recovery_agent.py     修復 agent
  follow_core.py        跟隨邏輯（車上和假車共用同一份）
  voice.py              語音輸入
  perceptor.yaml        地點、範圍、topics、所有門檻
  test/                 測試
car/nooa_follow/        車上的跟隨節點、行為樹、YOLO 啟動與部署腳本
detector/               Grounding DINO 偵測服務
maps/ZED_02b/           目前的 ZED 地圖與地點對照圖
docs/                   交接文件（HANDOFF_nooa_agent.md 有完整的實測紀錄與踩過的坑）、架構圖
frontend/               網頁 UI（aiohttp＋WebSocket，單一頁面，不用 build）
DEMO VIDEO/             demo 影片
```

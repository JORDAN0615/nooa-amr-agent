# NOOA AMR Agent

以自然語言指揮自主移動機器人（AMR）的 agent：操作員輸入「執行巡檢任務」「走到紙箱前面」「跟著我」，agent 會規劃步驟、呼叫機器人技能並回報結果。

本專案以 [NOOA](https://pypi.org/project/nooa/) agent 框架開發，運行於 Advantech MIC-732（Jetson AGX Orin）＋ NVIDIA Isaac Perceptor 3.2 ＋ Nav2。

**設計原則：模型負責決策，程式負責驗證。** 語言模型只能從技能清單中選擇動作；目標位置、參數與安全條件一律由確定性程式檢查，模型無法自行指定座標、略過檢查或直接控制馬達。

## Demo

巡檢任務：操作員輸入「執行巡檢任務」，agent 呼叫 `patrol` 技能，依序前往各巡檢點、在每一站拍攝四個方向並存入記憶，完成後自動返回起點。

![巡檢任務 Demo](docs/media/demo_patrol.gif)

完整影片：[巡檢任務](docs/media/demo_patrol.mp4)（3:24）・[多段導航：前往 205 後返回](docs/media/demo_2f.mp4)（1:42）・[物體偵測與測距](docs/media/demo_yolo.mp4)（0:10）

## 功能

| 能力 | 說明 |
|---|---|
| 導航 | 前往具名地點或指定座標；出發前檢查目標點車身是否與障礙物重疊、Nav2 能否規劃路徑 |
| 物體搜尋 | Grounding DINO 開放詞彙偵測 ＋ ZED X 深度量測，可回報位置或駛至物體前方 |
| 人員跟隨 | 車端 YOLOv8 ＋ BoT-SORT 追蹤，持續跟隨指定人員，目標遺失時自動停止 |
| 巡檢與記憶 | 依固定路線巡檢並拍照，由 VLM 產生描述後存檔，可依時間、地點查詢歷史紀錄 |
| 排程 | 以對話建立 cron 排程，例如「每 3 小時巡檢一次」 |
| 定位修復 | 定位異常時由修復 agent 透過 cuVGL 重新定位，四項一致性檢查全數通過才套用，否則停車交由人員處理 |

## 系統架構

![系統架構](docs/img/agent_architecture.png)

| 層級 | 職責 | 實作位置 |
|---|---|---|
| **System 2**：規劃 | 根據指令、機器人狀態與上一步結果，從技能清單選擇下一個動作 | `robot/agent.py`、`robot/skills/`、`robot/AGENT.md` |
| **Harness**：控管 | 參數驗證、「不要動」時封鎖移動類動作、重試與步數上限、操作紀錄、隨時可中止 | `robot/agent.py` |
| **System 1**：執行 | 技能實作與安全檢查：定位健康、地圖邊界、停車空間、逾時 | `robot/ros2_backend.py`、`robot/object_nav.py`、`robot/parking.py` |
| **System 0**：車端 | Isaac Perceptor（cuVSLAM、cuVGL、nvblox）、Nav2、ZED X、YOLO 跟隨節點 | 機器人端（`car/nooa_follow/`） |

### 技能

標示 ✓ 的技能會移動機器人，在操作員要求「不要動」時一律封鎖。

| 技能 | 工具 | 移動 | 功能 |
|---|---|:---:|---|
| navigation | `go_to_place`、`go_to_pose`、`turn` | ✓ | 前往具名地點、指定座標，或原地旋轉 |
| objects | `look_for` | | 搜尋物體並回報位置與距離 |
| | `go_to_object` | ✓ | 駛至物體前方 0.6 m 並面向物體 |
| vision | `look` | | 拍攝前方影像，交由規劃模型判讀 |
| localization | `where_am_i` | | 查詢目前位置與定位狀態 |
| | `relocalize` | ✓ | 啟動定位修復 agent |
| people | `list_people`、`find_person` | | 列出偵測到的人員，或依描述找出特定人員 |
| | `follow_person` | ✓ | 跟隨指定人員 |
| memory | `remember_here`、`recall` | | 記錄目前畫面；查詢歷史紀錄 |
| patrol | `patrol` | ✓ | 執行巡檢路線 |
| schedule | `schedule_task`、`list_schedules` 等 | | 建立與管理排程 |

新增工具只需在對應的 skill 類別中加入 `@tool` 方法，提供給模型的說明會自動產生（見 `robot/skills/base.py`）。

## 環境需求

| 項目 | 規格 |
|---|---|
| 機器人 | Advantech MIC-732（Jetson AGX Orin 64GB，JetPack 6.2） |
| 定位與導航 | Isaac Perceptor 3.2（`--wheel-odom` 模式）、Nav2（MPPI） |
| 相機 | Stereolabs ZED X（1920×1200，NEURAL_LIGHT 深度） |
| 規劃模型 | OpenAI 相容 API，需支援影像輸入；設定於 `.nooa/llm_config.yaml` |
| 物體偵測 | Grounding DINO tiny（`detector/`，部署於車端容器） |
| 人員偵測 | yolo_ros ＋ YOLOv8n TensorRT（`car/nooa_follow/`） |
| 連線 | 控制端經 rosbridge（WebSocket）連線至機器人 |
| 控制端 | Python 3.12、[uv](https://docs.astral.sh/uv/) |

## 快速開始

```bash
uv sync

# 網頁控制台（http://127.0.0.1:8765）；--dry-run 只規劃與檢查，不移動機器人
uv run python -m frontend.server --dry-run

# 命令列
uv run python -m robot.agent                          # 互動模式
uv run python -m robot.agent "走到紙箱前面再回家"       # 執行單一指令
uv run python -m robot.agent --dry-run "去後面的走道"   # 僅規劃，不移動
uv run python -m robot.agent --voice                   # 啟用語音輸入
```

執行前，機器人端需啟動 rosbridge；使用人員跟隨功能時，需另外啟動 yolo_ros 與 person_follower（見 [`car/nooa_follow/README.md`](car/nooa_follow/README.md)）。地點、地圖範圍、ROS topic 與各項門檻值設定於 `robot/perceptor.yaml`。

> ⚠️ 網頁控制台沒有登入機制。使用 `--host 0.0.0.0` 開放區網連線時，任何可連線者都能操控機器人。

## 測試

測試使用模擬的 Perceptor（`robot/fake_rosbridge.py`），不需要實體機器人：

```bash
uv run python -m robot.test.test_agent            # agent 與 harness
uv run python -m robot.test.test_skills           # 技能與工具定義
uv run python -m robot.test.test_object_nav       # 物體搜尋與停車點
uv run python -m robot.test.test_follow           # 人員跟隨
uv run python -m robot.test.test_recovery_agent   # 定位修復
uv run python -m robot.test.eval_agent_rules      # 以實際模型評估工具選擇（需連線至模型服務）
```

所有測試位於 `robot/test/`。

## 專案結構

```
robot/            agent 主程式、技能、機器人介面、定位修復、測試
  agent.py          操作員 agent 與 harness（主要進入點）
  skills/           各領域技能：navigation、objects、vision、localization、people、memory、patrol、schedule
  perceptor.yaml    地點、巡檢路線、ROS topic 與門檻值
frontend/         網頁控制台（aiohttp ＋ WebSocket，無需建置）
car/nooa_follow/  車端人員跟隨節點、Nav2 行為樹與部署腳本
detector/         Grounding DINO 偵測服務
maps/             地圖與地點對照圖
docs/             架構圖、Demo 影片與交接文件
```

## 延伸文件

- [`docs/HANDOFF_nooa_agent.md`](docs/HANDOFF_nooa_agent.md)：完整實測紀錄與已知問題
- [`frontend/README.md`](frontend/README.md)：網頁控制台操作說明
- [`car/nooa_follow/README.md`](car/nooa_follow/README.md)：車端跟隨節點的部署與回復
- [`robot/AGENT.md`](robot/AGENT.md)：agent 的行為規則

# NOOA AMR Agent 網頁 UI

在瀏覽器跟 agent 對話、看相機、看 YOLO／DINO 的框，以及 agent 每一步做了什麼。

```bash
uv run python -m frontend.server --dry-run     # 只規劃、不動車（先用這個試）
uv run python -m frontend.server               # 會動車
# 打開 http://127.0.0.1:8765
```

選項：`--url ws://<車>:9090`（預設用 `robot/perceptor.yaml` 的 rosbridge）、`--port 8765`、
`--host 0.0.0.0`（讓同網段的電腦也能開；**沒有登入機制**，任何連得到的人都能下指令讓車子動，小心使用）。

前提跟終端機版一樣：車上要開 rosbridge；要看 YOLO 框、用「看到的人／跟著我」，車上要開 yolo_ros 和 person_follower。

## 畫面

| 區塊 | 內容 |
|---|---|
| 左上：大畫面 | 前方 ZED X 即時影像（約 6 fps、縮到 960 寬）。下 `look_for`／`go_to_object` 時切成 **DINO 分析的那一張**：橘框是候選、綠框是選中的（附深度）；工具結束 3 秒後回到即時畫面。`go_to_object` 開車超過 5 秒時，主畫面回到即時，DINO 那張縮到右下角。下 `list_people`／`follow_person` 時，即時畫面上畫 **YOLO 框**（人有編號和距離）；勾「一直顯示 YOLO 框」就一直畫 |
| 左下：兩格 | 兩顆側邊 ZED X，預設不啟用（`frontend/config.yaml` 改 `enabled: true`；會多吃車上 CPU 和 WiFi） |
| 右上：對話 | 輸入指令、看 agent 的回答（✅ 完成、❓ 問你、⛔ 停止），下面有常用指令。「停」＝終端機說「停」 |
| 右下：執行過程 | 每一步：模型思考中 → 選了哪個 tool（橘色＝會動車）、參數、理由、花多久、結果；`look` 的照片和 DINO 的框（點了放大）；被程式擋下的步驟（虛線）。勾「顯示原始 log」看完整 log |
| 上方 | 連線、DRY-RUN、定位狀態、車子位置 |

## 怎麼接起來的

```
瀏覽器 ⇄ WebSocket /ws ⇄ frontend/server.py（同一個 process 跑 RobotAgent）⇄ rosbridge ⇄ 車子
  相機      sensor_msgs/CompressedImage（config.yaml 的 cameras），Mac 縮圖再送
  YOLO 框   /follow_person/boxes（車上 person_follower 發的 JSON 2D 框）
  DINO 框   robot.object_nav.OBSERVERS（每次偵測：照片、候選框、選中的框）
  agent     RobotAgent.on_event（turn_start / thinking / tool_start / tool_end / rejected / turn_end）
```

一次只跑一句話；執行中再送會提示「還在執行上一句」。照片從 `runs/` 提供（`/runs/...`）。

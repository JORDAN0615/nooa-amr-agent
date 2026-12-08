# nooa_follow：車上的跟隨人節點

**狀態（2026-11-30）**：已裝到車上（Jordan 同意），還沒接相機跑、還沒跟隨。跟隨邏輯在 `robot/follow_core.py`，
Mac 上用 `uv run python -m robot.test.test_follow` 測過。之後每一步（啟動節點、試跟隨）都要 Jordan 本人同意。

## 車上現況（2026-11-30 安裝）

- 車上 `~/nooa_follow/`（container 裡是 `/work`）：`ws/src/yolo_ros`（4.7.1，已 colcon build）、`pylib/`、
  `yolov8n.pt`、`yolov8n.engine`、`person_follower_node.py`、`follow_core.py`、`follow_person_v3.xml`。
- container **`nooa-follow`**：image `isaac_ros_dev-aarch64-saetest3`、`--runtime nvidia --network host --ipc host`
  （ipc host 讓 FastDDS 共享記憶體跟 Perceptor 通）、`ROS_DOMAIN_ID=99`、`PYTHONPATH=/work/pylib`、`--restart no`
  （車子重開要 `docker start nooa-follow`）。不碰 Perceptor container。
- pylib（`pip --no-deps --target`，不動 image 的 torch 2.5 nv24.08）：ultralytics 8.4.6、lap、polars、ultralytics-thop、
  **torchvision 0.20.0（在車上用原始碼編的）**。PyPI 的 torchvision 跟 NVIDIA 版 torch 不相容（`torchvision::nms does
  not exist`），Jetson AI Lab 只有 0.23 以上；ultralytics 一 import 就要 torchvision（SAM3 模組），所以只能自己編：
  `BUILD_VERSION=0.20.0 TORCH_CUDA_ARCH_LIST=8.7 FORCE_CUDA=1 TORCHVISION_USE_{PNG,JPEG,WEBP,NVJPEG,VIDEO_CODEC,FFMPEG}=0
  python3 setup.py bdist_wheel`（約 5 分鐘），wheel 在 `torchvision_src/dist/`。
- TensorRT：`YOLO("yolov8n.pt").export(format="engine", half=True, imgsz=640, device=0, simplify=False)`
  （`simplify=False`＋`YOLO_AUTOINSTALL=False`：不用 onnxslim / onnxruntime，ultralytics 不會自己 pip install）。
  實測 Perceptor 沒跑時每張約 16 ms（含前後處理），真車照片框到 person 0.84；BoT-SORT（lap）有編號。
- **2026-12-07 換成 YOLO26s**（Jordan 選的）：`~/nooa_follow/yolo26s.pt`（Ultralytics assets v8.4.0 官方檔，sha256 646f8bc3…）
  在車上轉成 `yolo26s.engine`（FP16、640，不用 NMS：輸出 1×300×6）。ultralytics 8.4.6、yolo_ros 4.7.1 原本就支援，
  套件沒動。`start_yolo.sh` 預設用它；換回舊的：`YOLO_MODEL=/work/yolov8n.engine ~/nooa_follow/start_yolo.sh zed`。
  不要轉 INT8（TensorRT 10.3 對不用 NMS 的模型有已知問題）。
- Nav2（`amr_navigation_narrow.yaml`）：planner `GridBased`、controller `FollowPath`（MPPI），bt_navigator 已載入
  GoalUpdater / RateController / ComputePathToPose / FollowPath，`follow_person_v3.xml` 不用改。
- **2026-11-30 實測（Hawk 開機模式，Perceptor 沒跑，只有相機）**：
  - yolo_ros 2D 接 `/hawk/left/image_rect`（1920x1200 rgb8）：detections 約 27 Hz、tracking 約 24 Hz；人一進畫面就有
    編號，15 秒內 139 次都是同一個編號，分數平均 0.86。GPU 25% → 約 90%，相機校正影像約 26 → 22 Hz
    （debug 影像 1920x1200 很重；正式跟隨時 `use_debug:=False`，Perceptor 一起跑時要再量）。
  - **坑 1**：yolo_ros 4.7.1 的 `yolo_node.on_activate` 會 `self.yolo.to(device)`，TensorRT `.engine` 不能 `.to()`
    （TypeError，node 卡在 Activating、沒有錯誤訊息）。車上這份已改成只對 `.pt` 呼叫（device 在 predict 時傳）。
  - **坑 2**：**一定要用 uid 1000 跑**（`docker exec -u 1000:1001 -e HOME=/tmp -e YOLO_CONFIG_DIR=/tmp/yolo_cfg`）。
    用 root 跑看得到 topic、收不到資料（FastDDS 共享記憶體），跟 SOP「Isaac container 一定要 `-u admin`」同一件事。
  - 啟動（2D，只驗證偵測，不動車）：
    `ros2 launch yolo_bringup yolo.launch.py model:=/work/yolov8n.engine tracker:=botsort.yaml device:=cuda:0
    half:=True imgsz_height:=640 imgsz_width:=640 threshold:=0.5 input_image_topic:=/hawk/left/image_rect
    image_reliability:=1 use_3d:=False use_debug:=True`（要先 colcon build `yolo_bringup`，已做）。
  - DINO（nooa-detector）用 Hawk 左眼影像：每張約 1.1 s（第一張 2.5 s）；person 0.89、office chair 0.92、
    white drawer cabinet 0.83 框對；「computer monitor」第一名框到椅子（所以 look_for 要規則篩＋VLM 挑）。
- **ZED X（最終相機，2026-11-30）**：前方是 `zed_48131268`（base_link → camera_link (0.2488, 0, 0.0457)），只有它開深度；
  `depth/depth_registered` 是 1920x1200 32FC1（公尺）、對齊左眼彩色。yolo_ros 3D 用 `start_yolo.sh zed`
  （`depth_image_units_divisor:=1`；車上直接讀未壓縮深度，不經過 WiFi）。**還沒在車上跑過 3D**（要 Jordan 同意）。
  啟動／停止：車上 `~/nooa_follow/start_yolo.sh zed|hawk [--debug] | stop`。
- **2026-11-30 ZED 3D 實測（Perceptor 沒跑；畫面裡沒有人，人的距離還沒驗）**：`/yolo/detections_3d` 約 9 Hz，
  `bbox3d.frame_id = base_link`（訊息 header 還是相機 frame，`person_follower` 看的是 `bbox3d.frame_id`）；
  一張椅子在前 1.97 m、右 1.50 m，8 秒內前後只跳 7 cm。**開 YOLO 後前方 ZED 彩色從約 23 Hz 掉到約 13 Hz**、
  CPU 20～40% → 30～60%（訂閱 1920x1200 原始彩色＋深度，每張約 9 MB）；建議相機那邊把 ZED 發布解析度降一半（960x600）。
  前方 ZED 驅動 09:26 UTC 曾當掉（exit -6，之前有 CORRUPTED FRAME、positional tracking diverged），重開後正常。
- **2026-12-01 ZED 3D ＋ person_follower 實測（Perceptor＋Nav2 都在跑，車子沒動）**：
  - 負載：YOLO 開之前 CPU 平均 61%、GPU 32%、load 約 19；開了之後 **CPU 90%（最高 97%）**、GPU 37%、load 約 35
    （車上桌面的 Foxglove Studio＋foxglove_bridge 同時吃 230～320%）。GPU 不是瓶頸，CPU 是。
  - 頻率：2D detections 約 11 Hz、tracking 約 10 Hz、**detections_3d 只有約 2.6 Hz**（Python 處理 1920x1200 深度）；
    前方 ZED 灰階（cuVSLAM／cuVGL 用）約 10 Hz、深度約 9.4 Hz（設定 15 fps）。
  - person_follower：`PYTHONPATH=/work:$PYTHONPATH`（不能整個蓋掉，不然找不到 rclpy）；只發 people/status、idle 不跟。
    agent `list_people` 回「1 人、1.7 m、左前 21°」，跟 look_for 量的椅子 1.67 m 一致。
  - 坐著的人（腳尖約在鏡頭前 2 m，是 Jordan 說的）：編號 38 穩定，bbox3d 中心 x = 1.51～1.53 m（base_link）
    ＝離鏡頭約 1.27 m。框包含往前伸的腿，yolo_ros 取框內深度的代表值，比腳的位置近。站著的人還沒量。
  - 測到一半（03:19 UTC）`map` frame 消失、`/planar_map_odom/status` 沒有發布者（程式還在）；關掉 YOLO 後還是沒回來。
    當時車上同時有兩個 planar_map_odom（`zed_crash_debug/perceptor_ess_989dc8e.launch.py` 和 `perceptor.launch.py`
    各一個，都 `publish_tf:=true`），相機那邊正在查 ZED 當機。原因未定。
- **2026-12-01 下午重新啟動（Jordan 同意）**：`nooa-follow` container 開著但只有 `sleep infinity`，
  yolo_ros／person_follower **不會自己起來**（agent 會回 "No /follow_person/people message"）。重新啟動：
  `~/nooa_follow/start_yolo.sh zed`，以及
  `docker exec -d -u 1000:1001 -e HOME=/tmp nooa-follow bash -c "source /opt/ros/humble/setup.bash && source /work/ws/install/setup.bash && cd /work && python3 person_follower_node.py > /tmp/follower.log 2>&1"`
  （`cd /work` 就找得到 follow_core）。這次 detections_3d 約 14.5 Hz；follower 發 people/status，idle。
- （舊）**Hawk 模式下 agent 的相機設定要改**：`perceptor.yaml` 的 `camera:` 還是 Orbbec 的 `/front_upper_window/color`、
  `/depth`，Hawk 沒有這些 topic；深度要等 Perceptor 的 ESS。
- **行為樹檔案放在 Nav2 看得到的地方**（Jordan 選的，2026-11-30）：bt_navigator 跑在 Perceptor container，看不到
  `nooa-follow` 的 `/work`。放在車上 `~/workspaces/isaac_ros-dev/nooa_follow_bt/follow_person_v3.xml`（相機工作區底下
  的新資料夾，不改既有檔案），Perceptor 裡是 `/workspaces/isaac_ros-dev/nooa_follow_bt/follow_person_v3.xml`；
  `person_follower` 的 `behavior_tree` 參數預設就是這個。改了 `follow_person_v3.xml` 要重新複製過去。
- **還沒確認（要相機）**：Hawk 左眼校正影像、ESS 深度（格式）、CameraInfo 的 topic 名稱；Perceptor 跑起來時的
  GPU 負載和 cuVSLAM 有沒有受影響；`/speed_limit` 有沒有被 controller_server 訂閱。

## 組成

```
yolo_ros 4.7.1（Python 版，現成）   偵測 person + BoT-SORT 編號 + 深度轉 3D（target_frame = base_link）
  → /yolo/detections_3d、/yolo/dbg_image（Foxglove 看編號）
person_follower_node.py（這裡）    base_link → map（用影像時間）、跟誰、安全規則、看門狗
  → /goal_update、/speed_limit、navigate_to_pose（behavior_tree = follow_person_v3.xml）
  ⇄ /follow_person/{cmd,status,people}（JSON String，Mac 的 agent 經 rosbridge 讀寫）
```

## 上車前要確認（只讀）

1. Hawk 的影像、深度、CameraInfo topic 名稱和格式（深度 16UC1 → `depth_image_units_divisor` 1000；32FC1 不用）。
   YOLO 要吃**左眼校正後**的影像，像素才對得上 ESS 深度。
2. Nav2：bt_navigator 有沒有 GoalUpdater 等 BT 節點、planner / controller 名稱（見 `follow_person_v3.xml` 開頭）、
   controller_server 有沒有訂閱 `/speed_limit`。
3. GPU 負載（Perceptor 已經在用）。

## 上車步驟（要同意）

比照 `nooa-detector`：用 Perceptor 的 image 另開 container `nooa-follow`，**不碰 Perceptor container**。

1. 把 yolo_ros 4.7.1、這個資料夾、`robot/follow_core.py` 放到車上 `~/nooa_follow/`。
2. pip 套件裝到 `~/nooa_follow/pylib`，`--no-deps`、不動 image 內建的 torch；colcon build `yolo_msgs`、`yolo_ros`。
3. 在 Orin 上把 `yolov8n.pt` 轉成 TensorRT `yolov8n.engine`。
4. 先只開 yolo_ros：Foxglove 看編號穩不穩、量延遲和 GPU、cuVSLAM 有沒有受影響（車子不動）。
5. 再開 person_follower，Jordan 在現場、低速試跟隨。

啟動（topic 名稱等 Hawk 確認後再填）：

```bash
ros2 launch yolo_bringup yolov8.launch.py model:=/work/nooa_follow/yolov8n.engine tracker:=botsort.yaml \
  use_3d:=True target_frame:=base_link input_image_topic:=<Hawk 左眼校正影像> \
  input_depth_topic:=<ESS 深度> input_depth_info_topic:=<深度 CameraInfo>
PYTHONPATH=/work/nooa_follow python3 /work/nooa_follow/person_follower_node.py \
  --ros-args -p behavior_tree:=/workspaces/isaac_ros-dev/nooa_follow_bt/follow_person_v3.xml
```

## 網頁 UI 縮圖節點（ui_video_node.py，2026-12-02）

ZED 原圖每張 0.7 MB 經 rosbridge 轉會塞爆它（跑了 22 小時漲到 20 GB 記憶體，相機 0.1 fps、agent 連線被拖斷）。
這個節點在車上把 `/zed_48131268/zed_node/rgb/color/rect/image/compressed` 縮成 960 寬 JPEG，發 `/nooa_ui/front/compressed`
（約 50～80 KB、最多 10 fps、沒人看就不做事），網頁改讀它：0.1 → 約 6 fps（ZED 本身約 8 fps，車上負載高）。
約 22% CPU。啟動指令在檔案開頭；deploy.sh 會一起更新、重開。車子重開後要手動啟動（跟 yolo_ros、person_follower 一樣）。

2026-12-08 加左右相機（Jordan：「先跟前相機一樣」）：同一個程式處理三顆，設定都一樣（960 寬、品質 70、最多 10 fps）。
`/nooa_ui/{front,left,right}/compressed`，左 = 46097869、右 = 46029629。某顆的輸出沒人訂閱超過 10 s，就連 ZED 的
壓縮影像也取消訂閱（ZED 只在有人訂閱時才壓 JPEG）；網頁 server 也是瀏覽器都關掉 30 s 後就取消訂閱。
實測三顆同時看（01:05Z，負載本來就高）：每顆約 6.5～7.5 fps、47～70 KB；縮圖程式約 34 ms/張、70% CPU，
左右 ZED 驅動各多約 20%（壓 JPEG），rosbridge 多約 18%；1 分鐘 load average 23 → 28（12 核）。吃不消時先調
frontend/config.yaml 的 camera_fps。

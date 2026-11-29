# nooa_follow：車上的跟隨人節點

⚠ **還沒上車**（2026-11-29 AMR 連不上）。這裡只有程式碼；跟隨邏輯在 `robot/follow_core.py`，Mac 上用
`uv run python -m robot.test.test_follow` 測過。上車的每一步都要 Jordan 本人同意。

## 組成

```
yolo_ros 4.7.1（Python 版，現成）   偵測 person + BoT-SORT 編號 + 深度轉 3D（target_frame = base_link）
  → /yolo/detections_3d、/yolo/dbg_image（Foxglove 看編號）
person_follower_node.py（這裡）    base_link → map（用影像時間）、跟誰、安全規則、看門狗
  → /goal_update、/speed_limit、navigate_to_pose（behavior_tree = follow_person.xml）
  ⇄ /follow_person/{cmd,status,people}（JSON String，Mac 的 agent 經 rosbridge 讀寫）
```

## 上車前要確認（只讀）

1. Hawk 的影像、深度、CameraInfo topic 名稱和格式（深度 16UC1 → `depth_image_units_divisor` 1000；32FC1 不用）。
   YOLO 要吃**左眼校正後**的影像，像素才對得上 ESS 深度。
2. Nav2：bt_navigator 有沒有 GoalUpdater 等 BT 節點、planner / controller 名稱（見 `follow_person.xml` 開頭）、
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
  --ros-args -p behavior_tree:=/work/nooa_follow/follow_person.xml
```

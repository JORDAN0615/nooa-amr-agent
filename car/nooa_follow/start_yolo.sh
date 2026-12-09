#!/usr/bin/env bash
# 在車上的 nooa-follow container 裡啟動 yolo_ros（偵測人＋BoT-SORT 編號，ZED 再加深度轉 3D）。
# 在 MIC 主機上執行（不是 container 裡）。啟動前要 Jordan 同意；不會讓車子動。
#
#   ~/nooa_follow/start_yolo.sh zed          # 前方 ZED X：彩色＋深度 → 3D（target_frame base_link）
#   ~/nooa_follow/start_yolo.sh hawk         # Hawk 左眼校正影像：只有 2D（沒有深度，ESS 要 Perceptor）
#   ~/nooa_follow/start_yolo.sh zed --debug  # 另外發 /yolo/dbg_image（Foxglove 看編號；1920x1200 很吃資源）
#   ~/nooa_follow/start_yolo.sh stop
#
# 兩個坑（2026-11-30）：
#   - 一定要用 uid 1000 跑：用 root 看得到 topic、收不到資料（FastDDS 共享記憶體），跟 SOP「-u admin」同一件事。
#   - yolo_ros 4.7.1 的 yolo_node 對 TensorRT .engine 呼叫 .to(device) 會卡在 Activating；車上這份已改掉。
#
# 降載（2026-12-03，Jordan 同意「先改 1、2」；tracking_node 75%、yolo_node 43% CPU）：
#   - 追蹤器 BoT-SORT → ByteTrack：BoT-SORT 的 GMC 在 1920x1200 大圖上算光流，是 tracking_node 的大宗。
#     代價：轉彎時編號比較容易換；person_follower 跟丟後會在最後位置附近重新認人（reacquire_m）。TRACKER=botsort.yaml 可換回。
#   - YOLO_MAX_RATE_HZ（預設 6）：yolo_node 每秒最多處理幾張（patch_yolo_rate.py 加的跳幀）。0 = 不限。
#     影像照樣收（rclpy 先反序列化），省的是轉換、前處理、推論；tracking_node 跟著偵測降頻。
#
# 模型（2026-12-07，Jordan：「換成這個 yolo」）：YOLOv8n → YOLO26s。COCO 37.3 → 48.6；AGX Orin TensorRT FP16 每張約
#   2.6 → 3.8 ms（GPU）。不用 NMS（end-to-end），CPU 不會變多。engine 在車上由 yolo26s.pt 轉（device-specific）：
#   docker exec -u 1000:1001 -e HOME=/tmp -e YOLO_CONFIG_DIR=/tmp/yolo_cfg -e YOLO_AUTOINSTALL=False nooa-follow \
#     python3 -c 'from ultralytics import YOLO; YOLO("/work/yolo26s.pt").export(format="engine", half=True, imgsz=640, device=0, simplify=False)'
#   不要用 INT8：TensorRT 10.3 對不用 NMS 的模型有已知問題。換回舊的：YOLO_MODEL=/work/yolov8n.engine。
set -Eeuo pipefail

CONTAINER=nooa-follow
ZED_NS=/zed_48131268/zed_node          # 前方 ZED X（三顆都開深度，YOLO 只跑這顆）
MODE="${1:-}"
DEBUG=False
[[ "${2:-}" == "--debug" ]] && DEBUG=True
TRACKER="${TRACKER:-bytetrack.yaml}"
YOLO_MAX_RATE_HZ="${YOLO_MAX_RATE_HZ:-6}"
YOLO_LAZY_SUB="${YOLO_LAZY_SUB:-1}"
YOLO_MODEL="${YOLO_MODEL:-/work/yolo26s.engine}"
# 2026-12-07 用 21 張車上真照片比：26s 大多更準、信心更高，但有一張正面站著的人只給 0.30（v8n 0.85）。先維持 0.35。
YOLO_THRESHOLD="${YOLO_THRESHOLD:-0.35}"

stop() {
  docker exec "$CONTAINER" pkill -INT -f yolo.launch.py 2>/dev/null || true
  sleep 3
  docker exec "$CONTAINER" pkill -f install/yolo_ros/lib 2>/dev/null || true
}

case "$MODE" in
  zed)
    # 只做 2D＋編號；人的距離由 person_follower 直接讀 ZED 深度、只取腳那塊（2026-12-01：detect_3d_node 讓延遲
    # 0.2 s → 0.8 s、只剩 6 Hz）。要舊的 3D 輸出用 zed3d。
    ARGS="input_image_topic:=$ZED_NS/rgb/color/rect/image use_3d:=False"
    ;;
  zed3d)
    ARGS="input_image_topic:=$ZED_NS/rgb/color/rect/image \
      use_3d:=True target_frame:=base_link \
      input_depth_topic:=$ZED_NS/depth/depth_registered \
      input_depth_info_topic:=$ZED_NS/depth/depth_registered/camera_info \
      depth_image_units_divisor:=1"     # ZED 深度是 32FC1 公尺（Orbbec 16UC1 公釐要 1000）
    ;;
  hawk)
    ARGS="input_image_topic:=/hawk/left/image_rect use_3d:=False"
    ;;
  stop)
    stop; echo "stopped"; exit 0
    ;;
  *)
    echo "usage: $0 zed|zed3d|hawk [--debug] | stop" >&2; exit 2
    ;;
esac

docker start "$CONTAINER" >/dev/null
if ! docker exec "$CONTAINER" test -f "$YOLO_MODEL"; then
  echo "no model $YOLO_MODEL in $CONTAINER (build the engine first, see the top of this script)" >&2; exit 2
fi
if docker exec "$CONTAINER" pgrep -f install/yolo_ros/lib >/dev/null; then
  echo "yolo_ros is already running in $CONTAINER (run: $0 stop)" >&2; exit 1
fi
docker exec -d -u 1000:1001 -e HOME=/tmp -e YOLO_CONFIG_DIR=/tmp/yolo_cfg -e YOLO_AUTOINSTALL=False \
  -e YOLO_MAX_RATE_HZ="$YOLO_MAX_RATE_HZ" -e YOLO_LAZY_SUB="$YOLO_LAZY_SUB" "$CONTAINER" \
  bash -c "source /opt/ros/humble/setup.bash && source /work/ws/install/setup.bash && cd /tmp && \
    nice -n 10 ros2 launch yolo_bringup yolo.launch.py model:=$YOLO_MODEL tracker:=$TRACKER device:=cuda:0 \
      half:=True imgsz_height:=640 imgsz_width:=640 threshold:=$YOLO_THRESHOLD image_reliability:=1 \
      use_debug:=$DEBUG $ARGS > /tmp/yolo.log 2>&1"
echo "started yolo_ros ($MODE, model=$(basename "$YOLO_MODEL"), threshold=$YOLO_THRESHOLD, tracker=$TRACKER, max ${YOLO_MAX_RATE_HZ} Hz, lazy=${YOLO_LAZY_SUB}, debug=$DEBUG); log: docker exec $CONTAINER tail -f /tmp/yolo.log"

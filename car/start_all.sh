#!/usr/bin/env bash
# 車子（MIC-732）開機後，一次把 NOOA 用到的東西全部啟動，最後檢查每一項。在 Mac 的 nooa-lab 裡執行。
#
#   car/start_all.sh            # 啟動全部 + 檢查（車子不會動）
#   car/start_all.sh --check    # 只檢查（唯讀，不啟動也不重開任何東西）
#   car/start_all.sh --ui       # 啟動全部 + 檢查 + 在 Mac 開網頁 UI（會動車模式，http://127.0.0.1:8765）
#
# 啟動順序（每一步已經在跑就跳過）：
#   1. 等 SSH 連得上
#   2. Perceptor + Nav2 + Foxglove bridge（相機 session 的 start_amr_perceptor_nav_zed.sh --wheel-odom：
#      會先開 Isaac / 下位機 container、三顆 ZED、定位紀錄程式）。cuVSLAM 5 分鐘內沒定位成功時，
#      腳本不會開 Nav2：這裡再多等 5 分鐘，定位成功就用同一條指令把 Nav2 開起來（2026-12-02 早上就是這樣）
#   3. rosbridge（9090）
#   4. DINO 偵測服務（nooa-detector container，離線）
#   5. YOLO（只做 2D＋編號）、person_follower（跟隨、YOLO 框 topic）、ui_video_node（網頁縮圖）
#   6. 檢查：ZED、cuVSLAM 定位、守門程式、Nav2、rosbridge、DINO、YOLO、跟隨、縮圖、底盤 /odom
# 不會碰：movensys / Nucleus container、hf-dl-superv、相機和 Perceptor 的設定檔。不用 sudo。
set -uo pipefail

HOST="${AMR_HOST:-mic-732@172.17.16.49}"
ISAAC=isaac_ros_dev-aarch64-saetest3-container
WS=/workspaces/isaac_ros-dev
MODE="start"
UI=0
for a in "$@"; do
  case "$a" in
    --check) MODE="check" ;;
    --ui) UI=1 ;;
    *) echo "usage: $0 [--check] [--ui]" >&2; exit 2 ;;
  esac
done

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
ok() { printf '  \033[32m✓\033[0m %s\n' "$*"; }
bad() { printf '  \033[31m✗\033[0m %s\n' "$*"; FAILED=$((FAILED + 1)); }
FAILED=0
r() { ssh -o ConnectTimeout=6 -o ServerAliveInterval=10 "$HOST" "$@"; }
# 在 nooa-follow container 裡跑 ros2（uid 1000：FastDDS 共享記憶體才收得到資料）
ros() { r "docker exec -u 1000:1001 -e HOME=/tmp nooa-follow bash -c 'source /opt/ros/humble/setup.bash; $1' 2>&1 | grep -v RTPS"; }

say "1. 等車子連得上"
for i in $(seq 1 60); do
  r true 2>/dev/null && { ok "SSH 連上 ($HOST)"; break; }
  [[ $i == 60 ]] && { bad "5 分鐘都連不上 $HOST（車子開機了嗎？IP 換了的話用 AMR_HOST=...）"; exit 1; }
  sleep 5
done

if [[ $MODE == start ]]; then
  say "2. Perceptor + Nav2"
  if r "pgrep -f 'perceptor.launch.py' >/dev/null && pgrep -f 'nav2_bt_navigator/bt_navigator' >/dev/null"; then
    ok "已經在跑，跳過（要重開請自己跑相機 session 的腳本）"
  else
    out=$(r "bash ~/workspaces/isaac_ros-dev/src/amr_perceptor_bringup/scripts/start_amr_perceptor_nav_zed.sh --wheel-odom" 2>&1)
    echo "$out" | grep -vE "^  (nav2|perceptor|bridge): PID" | tail -6 | sed 's/^/    /'
    if echo "$out" | grep -q "startup completed"; then
      ok "Perceptor + Nav2 啟動完成"
    elif echo "$out" | grep -q "SDK localization/TF was not ready"; then
      D=$(echo "$out" | grep -oE "$WS/logs/amr_stack_startup/[0-9TZ_]+" | head -1)
      echo "    cuVSLAM 還沒定位成功，再等最多 5 分鐘…"
      for i in $(seq 1 60); do
        r "docker exec -u admin $ISAAC grep -q 'Successfully localized at' $D/perceptor.log" && break
        sleep 5
      done
      if r "docker exec -u admin $ISAAC grep -q 'Successfully localized at' $D/perceptor.log"; then
        r "docker exec -d -u admin -w $WS $ISAAC bash -lc \"source /opt/ros/humble/setup.bash; source $WS/install/setup.bash; export ROS_DOMAIN_ID=99 FASTRTPS_DEFAULT_PROFILES_FILE=$WS/src/amr_perceptor_bringup/config/fastdds_large_shm.xml; exec ros2 launch nav2_bringup navigation_launch.py use_sim_time:=False params_file:=$WS/src/amr_perceptor_bringup/config/amr_navigation_narrow.yaml > $D/nav2.log 2>&1\""
        for i in $(seq 1 45); do r "docker exec -u admin $ISAAC grep -q 'Managed nodes are active' $D/nav2.log" && break; sleep 2; done
        r "docker exec -u admin $ISAAC grep -q 'Managed nodes are active' $D/nav2.log" && ok "定位成功後補開 Nav2" || bad "Nav2 沒起來（$D/nav2.log）"
      else
        bad "cuVSLAM 10 分鐘都沒定位成功：車頭轉向特徵多的地方（貨架、桌子），再跑一次這支"
      fi
    else
      bad "Perceptor 腳本失敗（上面是最後幾行）"
    fi
  fi

  say "3. rosbridge"
  if r "pgrep -f 'rosbridge_server/rosbridge_websocket' >/dev/null"; then
    ok "已經在跑"
  else
    r "docker exec -d -u admin -e ROS_DOMAIN_ID=99 $ISAAC bash -c 'source /opt/ros/humble/setup.bash && ros2 launch rosbridge_server rosbridge_websocket_launch.xml port:=9090 > /tmp/rosbridge.log 2>&1'"
    sleep 6; ok "已啟動"
  fi

  say "4. DINO 偵測服務（nooa-detector）"
  r "docker start nooa-detector >/dev/null"
  if r "docker exec nooa-detector pgrep -f detect_server.py >/dev/null"; then
    ok "已經在跑"
  else
    r "docker exec -d nooa-detector bash -c 'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODEL=IDEA-Research/grounding-dino-tiny PORT=8095 python3 detect_server.py > /work/detect_server.log 2>&1'"
    ok "已啟動（載入模型約 30 秒）"
  fi

  say "5. YOLO、跟隨節點、網頁縮圖（nooa-follow）"
  r "docker start nooa-follow >/dev/null"
  if r "docker exec nooa-follow pgrep -f 'install/yolo_ros/lib' >/dev/null"; then ok "YOLO 已經在跑"
  else r "~/nooa_follow/start_yolo.sh zed" | sed 's/^/    /'; fi
  F='source /opt/ros/humble/setup.bash && source /work/ws/install/setup.bash && cd /work'
  if r "docker exec nooa-follow pgrep -f person_follower_node.py >/dev/null"; then ok "person_follower 已經在跑"
  else r "docker exec -d -u 1000:1001 -e HOME=/tmp nooa-follow bash -c '$F && python3 person_follower_node.py > /tmp/follower.log 2>&1'"; ok "person_follower 已啟動"; fi
  if r "docker exec nooa-follow pgrep -f ui_video_node.py >/dev/null"; then ok "ui_video_node 已經在跑"
  else r "docker exec -d -u 1000:1001 -e HOME=/tmp nooa-follow bash -c '$F && python3 ui_video_node.py > /tmp/ui_video.log 2>&1'"; ok "ui_video_node 已啟動"; fi
  echo "    等 30 秒讓 YOLO、DINO 載入模型…"; sleep 30
fi

say "6. 檢查"
hz() { ros "timeout 6 ros2 topic hz $1 2>/dev/null | grep average | tail -1" | awk '{print $3}'; }
check_hz() {  # topic 名稱 最低 Hz
  local v; v=$(hz "$2")
  if [[ -n "$v" ]] && awk "BEGIN{exit !($v >= $3)}"; then ok "$1：$v Hz"; else bad "$1：${v:-沒有訊息}（要 ≥ $3 Hz）"; fi
}
check_hz "前方 ZED 灰階（cuVSLAM 用）" /zed_48131268/zed_node/left/gray/rect/image 5
check_hz "前方 ZED 深度（nvblox 用）" /zed_48131268/zed_node/depth/depth_registered 5
check_hz "cuVSLAM 狀態" /visual_slam/status 5
st=$(ros "timeout 5 ros2 topic echo --once --full-length /planar_map_odom/status std_msgs/msg/String 2>/dev/null | head -1")
if echo "$st" | grep -q "localized=True" && echo "$st" | grep -q "reason=ok"; then ok "定位守門程式：localized=True、reason=ok"
else bad "定位守門程式：$(echo "$st" | grep -oE 'localized=[A-Za-z]+|reason=[a-z_]+' | tr '\n' ' ')"; fi
if r "docker exec -u admin $ISAAC bash -lc 'source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=99; timeout 8 ros2 lifecycle get /bt_navigator 2>/dev/null' | grep -q active"; then ok "Nav2：active"
else bad "Nav2 沒在 active"; fi
check_hz "底盤里程 /odom（下位機）" /odom 10
nc -z -w3 "${HOST#*@}" 9090 && ok "rosbridge：9090 連得上" || bad "rosbridge：9090 連不上"
h=$(r "curl -s -m4 http://127.0.0.1:8095/health"); echo "$h" | grep -q '"ok": true' && ok "DINO 偵測服務：$h" || bad "DINO 偵測服務沒回應（剛啟動要等約 30 秒）"
check_hz "YOLO 追蹤" /yolo/tracking 5
check_hz "YOLO 框 topic（網頁用）" /follow_person/boxes 5
check_hz "跟隨節點 /follow_person/people" /follow_person/people 1
check_hz "網頁縮圖 /nooa_ui/front/compressed（有人訂閱才會發）" /nooa_ui/front/compressed 1
load=$(r "uptime | sed 's/.*load average: //'"); echo "    車上 load average：$load"
echo "    ⚠ 底盤能不能真的動，這裡驗不出來（要送速度指令）：急停、馬達電源、手動／自動模式請在現場確認"

if [[ $FAILED == 0 ]]; then printf '\n\033[32m全部正常\033[0m\n'; else printf '\n\033[31m%d 項有問題（看上面 ✗）\033[0m\n' "$FAILED"; fi

if [[ $UI == 1 ]]; then
  say "網頁 UI"
  cd "$(git rev-parse --show-toplevel)" || exit 1
  if curl -s -m2 -o /dev/null http://127.0.0.1:8765/; then echo "  已經在跑：http://127.0.0.1:8765"
  else nohup uv run python -m frontend.server --port 8765 > /tmp/nooa_ui.log 2>&1 &
       sleep 8; echo "  已啟動：http://127.0.0.1:8765（log：/tmp/nooa_ui.log）"; fi
fi
exit $FAILED

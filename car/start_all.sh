#!/usr/bin/env bash
# 車子（MIC-732）開機後，一次把 NOOA 用到的東西全部啟動，最後檢查每一項。在 Mac 的 nooa-lab 裡執行。
#
#   car/start_all.sh            # 啟動全部 + 檢查（車子不會動）
#   car/start_all.sh --check    # 只檢查（唯讀，不啟動也不重開任何東西）
#   car/start_all.sh --ui       # 啟動全部 + 檢查 + 在 Mac 開網頁 UI（會動車模式，http://127.0.0.1:8765）
#   car/start_all.sh --ui-mic   # 啟動全部 + 檢查 + 在 MIC-732 本機開網頁 UI（直連 127.0.0.1:9090，http://<車>:8766）
#   car/start_all.sh --follow   # 另外開 YOLO＋跟隨節點（nooa-follow）；預設不開（2026-12-08 Jordan：省車上 CPU）
#
# 啟動順序（每一步已經在跑就跳過）：
#   1. 等 SSH 連得上
#   2. Perceptor + Nav2 + Foxglove bridge（相機 session 的 start_amr_perceptor_nav_zed.sh --wheel-odom：
#      會先開 Isaac / 下位機 container、三顆 ZED、定位紀錄程式）。cuVSLAM 5 分鐘內沒定位成功時，
#      腳本不會開 Nav2：這裡再多等 5 分鐘，定位成功就用同一條指令把 Nav2 開起來（2026-12-02 早上就是這樣）
#   3. rosbridge（9090）
#   4. DINO 偵測服務（nooa-detector container，離線）
#   5. ui_video_node（網頁縮圖）：自己的 container nooa-ui-video（--restart unless-stopped，開機會自己起來）
#   6. 只有 --follow：YOLO（只做 2D＋編號）、person_follower（跟隨、YOLO 框 topic），在 nooa-follow
#   7. 檢查：ZED、cuVSLAM 定位、守門程式、Nav2、rosbridge、DINO、縮圖、底盤 /odom（--follow 才查 YOLO、跟隨）
# rosbridge 用 docker exec 開時一定要帶 -e ROS_DOMAIN_ID=99：docker exec 不會繼承，少了會看不到任何 topic（2026-12-08）
# pgrep 用 '[p]attern'：不然會比對到 ssh 送過去的這行指令本身，全部誤判成「已經在跑」（2026-12-02）。
# 不會碰：movensys / Nucleus container、hf-dl-superv、相機和 Perceptor 的設定檔。不用 sudo。
set -uo pipefail

HOST="${AMR_HOST:-mic-732@172.17.16.68}"
ISAAC=isaac_ros_dev-aarch64-saetest3-container
WS=/workspaces/isaac_ros-dev
MODE="start"
UI=0
UI_MIC=0
FOLLOW=0
for a in "$@"; do
  case "$a" in
    --check) MODE="check" ;;
    --ui) UI=1 ;;
    --ui-mic) UI_MIC=1 ;;
    --follow) FOLLOW=1 ;;
    *) echo "usage: $0 [--check] [--ui] [--ui-mic] [--follow]" >&2; exit 2 ;;
  esac
done

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
ok() { printf '  \033[32m✓\033[0m %s\n' "$*"; }
bad() { printf '  \033[31m✗\033[0m %s\n' "$*"; FAILED=$((FAILED + 1)); }
FAILED=0
r() { ssh -o ConnectTimeout=6 -o ServerAliveInterval=10 "$HOST" "$@"; }
# 在 nooa-ui-video container 裡跑 ros2（uid 1000：FastDDS 共享記憶體才收得到資料；nooa-follow 預設不開了）
ros() { r "docker exec -u 1000:1001 -e HOME=/tmp -e ROS_DOMAIN_ID=99 nooa-ui-video bash -c 'source /opt/ros/humble/setup.bash; source /work/ws/install/setup.bash 2>/dev/null; $1' 2>&1 | grep -v RTPS"; }

say "1. 等車子連得上"
for i in $(seq 1 60); do
  r true 2>/dev/null && { ok "SSH 連上 ($HOST)"; break; }
  [[ $i == 60 ]] && { bad "5 分鐘都連不上 $HOST（車子開機了嗎？IP 換了的話用 AMR_HOST=...）"; exit 1; }
  sleep 5
done

if [[ $MODE == start ]]; then
  say "2. Perceptor + Nav2"
  if r "pgrep -f '[p]erceptor.launch.py' >/dev/null && pgrep -f '[n]av2_bt_navigator/bt_navigator' >/dev/null"; then
    ok "已經在跑，跳過（要重開請自己跑相機 session 的腳本）"
  elif r "pgrep -f '[p]erceptor.launch.py' >/dev/null"; then
    # Perceptor 在跑、Nav2 還沒：通常是有人手動跑的腳本還在等定位（模式可能不同，例如 2F 不加 --wheel-odom）。
    # 不要再跑一次 --wheel-odom 的腳本蓋掉它（2026-12-03）。
    ok "Perceptor 已經在跑（Nav2 還沒起來，應該還在等定位），不重跑；Nav2 交給原本那支腳本"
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

  say "3. rosbridge（含自動重啟 watchdog）"
  if r "pgrep -f '[r]un_rosbridge_watchdog.sh' >/dev/null"; then
    ok "watchdog 已在跑"
  elif r "test -x ~/nooa_follow/run_rosbridge_watchdog.sh"; then
    r "nohup bash ~/nooa_follow/run_rosbridge_watchdog.sh </dev/null >> /tmp/rosbridge_watchdog.log 2>&1 &"
    sleep 6; ok "watchdog 已啟動（/tmp/rosbridge_watchdog.log）"
  elif r "pgrep -f '[r]osbridge_server/rosbridge_websocket' >/dev/null"; then
    ok "已經在跑（未裝 watchdog）"
  else
    r "docker exec -d -u admin -e ROS_DOMAIN_ID=99 -e FASTRTPS_DEFAULT_PROFILES_FILE=/usr/local/share/middleware_profiles/rtps_udp_profile.xml $ISAAC bash -c 'source /opt/ros/humble/setup.bash && ros2 launch rosbridge_server rosbridge_websocket_launch.xml port:=9090 > /tmp/rosbridge.log 2>&1'"
    sleep 6; ok "已啟動"
  fi

  say "4. DINO 偵測服務（nooa-detector）"
  r "docker start nooa-detector >/dev/null"
  if r "docker exec nooa-detector pgrep -f '[d]etect_server.py' >/dev/null"; then
    ok "已經在跑"
  else
    r "docker exec -d nooa-detector bash -c 'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODEL=IDEA-Research/grounding-dino-tiny PORT=8095 python3 detect_server.py > /work/detect_server.log 2>&1'"
    ok "已啟動（載入模型約 30 秒）"
  fi

  say "5. 網頁縮圖（nooa-ui-video）"
  if r "docker inspect nooa-ui-video >/dev/null 2>&1"; then
    r "docker start nooa-ui-video >/dev/null" && ok "nooa-ui-video 在跑" || bad "nooa-ui-video 起不來（docker logs nooa-ui-video）"
  else  # 第一次（或被刪掉）：建 container。只跑 ui_video_node，~/nooa_follow 唯讀掛進來
    r "docker run -d --name nooa-ui-video --restart unless-stopped --runtime nvidia --network host --ipc host -u 1000:1001 \
       -e HOME=/tmp -e ROS_DOMAIN_ID=99 -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp -v /home/mic-732/nooa_follow:/work:ro -w /work \
       isaac_ros_dev-aarch64-saetest3:latest bash -c 'source /opt/ros/humble/setup.bash && exec python3 ui_video_node.py' >/dev/null" \
      && ok "nooa-ui-video 已建立並啟動" || bad "nooa-ui-video 建立失敗"
  fi
  if r "docker exec nooa-follow pgrep -f '[u]i_video_node.py' >/dev/null 2>&1"; then
    bad "nooa-follow 裡還有一個舊的 ui_video_node（會跟 nooa-ui-video 重複發）：docker exec nooa-follow pkill -INT -f ui_video_node.py"
  fi

  if [[ $FOLLOW == 1 ]]; then
    say "6. YOLO、跟隨節點（nooa-follow，--follow）"
    r "docker start nooa-follow >/dev/null"
    if r "docker exec nooa-follow pgrep -f '[i]nstall/yolo_ros/lib' >/dev/null"; then ok "YOLO 已經在跑"
    else r "~/nooa_follow/start_yolo.sh zed" | sed 's/^/    /'; fi
    F='source /opt/ros/humble/setup.bash && source /work/ws/install/setup.bash && cd /work'
    if r "docker exec nooa-follow pgrep -f '[p]erson_follower_node.py' >/dev/null"; then ok "person_follower 已經在跑"
    else r "docker exec -d -u 1000:1001 -e HOME=/tmp nooa-follow bash -c '$F && nice -n 10 python3 person_follower_node.py > /tmp/follower.log 2>&1'"; ok "person_follower 已啟動（按需休眠、nice 10）"; fi
    echo "    等 30 秒讓 YOLO、DINO 載入模型…"; sleep 30
  else
    say "6. YOLO、跟隨節點：不開（要的話加 --follow）"
    echo "    等 20 秒讓 DINO 載入模型…"; sleep 20
  fi
fi
# --check：nooa-follow 有在跑就一起查 YOLO、跟隨
[[ $MODE == check ]] && r "docker exec nooa-follow true >/dev/null 2>&1" && FOLLOW=1

say "7. 檢查"
hz() { ros "timeout 6 ros2 topic hz $1 2>/dev/null | grep average | tail -1" | awk '{print $3}'; }
check_hz() {  # topic 名稱 最低 Hz
  local v; v=$(hz "$2")
  if [[ -n "$v" ]] && awk "BEGIN{exit !($v >= $3)}"; then ok "$1：$v Hz"; else bad "$1：${v:-沒有訊息}（要 ≥ $3 Hz）"; fi
}
check_hz "前方 ZED 灰階（cuVSLAM 用）" /zed_48131268/zed_node/left/gray/rect/image 5
check_hz "前方 ZED 深度（nvblox 用）" /zed_48131268/zed_node/depth/depth_registered 5
# cuVSLAM、定位、Nav2：用 agent 自己的連線方式（rosbridge）查。ros2 CLI 在車上常卡在 daemon（!rclpy.ok()），
# Isaac 的訊息型別在 nooa-follow 裡也沒有定義（2026-12-02 兩次誤判成 ✗）
probe=$(cd "$(git rev-parse --show-toplevel)" && PYTHONPATH=. uv run python - "${HOST#*@}" <<'PY' 2>&1 | grep '^RES '
import asyncio, sys
from robot.ros2_backend import Ros2Backend
async def m():
    async with Ros2Backend(url=f"ws://{sys.argv[1]}:9090") as be:
        await asyncio.sleep(3)
        st = be.ros.latest("/visual_slam/status", 5)
        print("RES slam", "ok" if st else "none")
        h = be.localization_health(); p = be._pose()
        print("RES loc", "ok" if h.get("ok") else "bad", h.get("why"), "|", None if not p else f"({p['x']:.2f}, {p['y']:.2f}, {p['yaw']:.0f}°)")
        ok, why = await be.plan_ok(p["x"] + 0.3, p["y"], p["yaw"]) if p else (False, "no pose")
        print("RES nav", "ok" if ok else "bad", why)
try:
    asyncio.run(m())
except Exception as e:
    print("RES err", repr(e)[:200])
PY
)
grep -q "^RES slam ok" <<<"$probe" && ok "cuVSLAM：有在發狀態" || bad "cuVSLAM：沒有狀態（$(grep '^RES' <<<"$probe" | head -1)）"
l=$(grep '^RES loc' <<<"$probe"); [[ "$l" == "RES loc ok"* ]] && ok "定位：${l#RES loc ok }" || bad "定位：${l#RES loc }"
n=$(grep '^RES nav' <<<"$probe"); [[ "$n" == "RES nav ok"* ]] && ok "Nav2：算得出路（${n#RES nav ok }）" || bad "Nav2：${n#RES nav }"
check_hz "底盤里程 /odom（下位機）" /odom 10
nc -z -w3 "${HOST#*@}" 9090 && ok "rosbridge：9090 連得上" || bad "rosbridge：9090 連不上"
h=$(r "curl -s -m4 http://127.0.0.1:8095/health"); echo "$h" | grep -q '"ok": true' && ok "DINO 偵測服務：$h" || bad "DINO 偵測服務沒回應（剛啟動要等約 30 秒）"
if [[ $FOLLOW == 1 ]]; then
  check_hz "YOLO 追蹤" /yolo/tracking 5
  check_hz "YOLO 框 topic（網頁用）" /follow_person/boxes 5
  check_hz "跟隨節點 /follow_person/people" /follow_person/people 1
else
  echo "    YOLO、跟隨節點沒開（--follow 才開），不檢查"
fi
vh=$(r "curl -s -m4 http://127.0.0.1:8096/health"); echo "$vh" | grep -q '"ok": true' && ok "網頁縮圖 HTTP MJPEG（:8096）：就緒" || bad "網頁縮圖 HTTP MJPEG（:8096）沒回應"
check_hz "網頁縮圖 ROS 備援 /nooa_ui/front/compressed（有人訂閱才會發）" /nooa_ui/front/compressed 1
load=$(r "uptime | sed 's/.*load average: //'"); echo "    車上 load average：$load"
echo "    ⚠ 底盤能不能真的動，這裡驗不出來（要送速度指令）：急停、馬達電源、手動／自動模式請在現場確認"

if [[ $FAILED == 0 ]]; then printf '\n\033[32m全部正常\033[0m\n'; else printf '\n\033[31m%d 項有問題（看上面 ✗）\033[0m\n' "$FAILED"; fi

if [[ $UI_MIC == 1 ]]; then
  say "網頁 UI（MIC-732 本機，:8766）"
  r "pkill -f '[r]un_nooa_agent_mic.sh' 2>/dev/null || true; pkill -f '[f]rontend.server.*8766' 2>/dev/null || true; sleep 2; nohup bash ~/nooa-lab/car/run_nooa_agent_mic.sh </dev/null >> /tmp/nooa_ui_mic.log 2>&1 &"
  sleep 6; echo "  已啟動：http://${HOST#*@}:8766（車上 log：/tmp/nooa_ui_mic.log）"
fi

if [[ $UI == 1 ]]; then
  say "網頁 UI"
  cd "$(git rev-parse --show-toplevel)" || exit 1
  # 一律重開：車子重開機時，網頁的自動重連會留著關機前的座標資料，位置會亂跳（2026-12-02）
  pkill -f "frontend.server" 2>/dev/null && sleep 2
  nohup uv run python -m frontend.server --port 8765 > /tmp/nooa_ui.log 2>&1 &
  sleep 8; echo "  已啟動：http://127.0.0.1:8765（log：/tmp/nooa_ui.log）"
fi
exit $FAILED

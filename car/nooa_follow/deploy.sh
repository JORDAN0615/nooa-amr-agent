#!/usr/bin/env bash
# 把某個 git 版本的跟隨程式放到車上、重開 person_follower（在 Mac 的 nooa-lab 裡執行）。
#
#   car/nooa_follow/deploy.sh                    # 目前 HEAD
#   car/nooa_follow/deploy.sh demo-follow-v1     # 回到可以跑的 demo 版（不好就回這版）
#   car/nooa_follow/deploy.sh e0e847b            # 任何 commit / tag
#   git tag -l 'demo-*'                          # 有哪些 demo 版
#
# 會放的檔案：follow_core.py、person_follower_node.py、follow_person_v*.xml（那個版本的行為樹，Nav2 讀的也放一份）、
# start_yolo.sh、patch_detect_3d_legs.py、ui_video_node.py（網頁 UI 縮圖，也會重開）。只重開 person_follower；YOLO 不重開（start_yolo.sh 或 patch 變了才要，
# 腳本會提醒）。會讓車上的跟隨邏輯換版本，要 Jordan 同意。車子不會動（沒有在跟隨時才放）。
set -Eeuo pipefail

REF="${1:-HEAD}"
HOST="${AMR_HOST:-mic-732@172.17.16.68}"
cd "$(git rev-parse --show-toplevel)"
git rev-parse --verify --quiet "$REF^{commit}" >/dev/null || { echo "沒有這個版本：$REF" >&2; exit 2; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
BT=$(git ls-tree --name-only "$REF" car/nooa_follow/ | grep -E 'follow_person(_v[0-9]+)?\.xml$' | sort -V | tail -1)
[[ -n "$BT" ]] || { echo "$REF 裡沒有行為樹 follow_person*.xml" >&2; exit 2; }
BTN=$(basename "$BT")                     # 檔名有版本號：bt_navigator 依檔名快取，舊版用舊檔名
for f in robot/follow_core.py car/nooa_follow/person_follower_node.py "$BT" \
         car/nooa_follow/start_yolo.sh car/nooa_follow/patch_detect_3d_legs.py car/nooa_follow/patch_yolo_rate.py car/nooa_follow/ui_video_node.py; do
  git show "$REF:$f" > "$TMP/$(basename "$f")" 2>/dev/null || rm -f "$TMP/$(basename "$f")"   # 舊版沒有 ui_video_node
done
chmod +x "$TMP/start_yolo.sh"

# 正在跟隨就不換（換版本會中斷跟隨）
state=$(ssh -o ConnectTimeout=5 "$HOST" 'docker exec -u 1000:1001 -e HOME=/tmp nooa-follow bash -c "source /opt/ros/humble/setup.bash; timeout 4 ros2 topic echo --once --full-length /follow_person/status std_msgs/msg/String 2>/dev/null | head -1"' 2>/dev/null || true)
if echo "$state" | grep -qE '"state": "(following|holding|searching)"'; then
  echo "車子正在跟隨，先說「停」再換版本" >&2; exit 3
fi

yolo_changed=0
for f in start_yolo.sh patch_detect_3d_legs.py patch_yolo_rate.py; do
  [[ -f "$TMP/$f" ]] || continue
  if ! ssh "$HOST" "cat ~/nooa_follow/$f" 2>/dev/null | cmp -s - "$TMP/$f"; then yolo_changed=1; fi
done

scp -q "$TMP"/{follow_core.py,person_follower_node.py,"$BTN",start_yolo.sh,patch_detect_3d_legs.py} \
  "$HOST:nooa_follow/"
[[ -f "$TMP/patch_yolo_rate.py" ]] && scp -q "$TMP/patch_yolo_rate.py" "$HOST:nooa_follow/"
if [[ -f "$TMP/ui_video_node.py" ]]; then                   # 網頁 UI 的縮圖節點：一起更新、重開
  scp -q "$TMP/ui_video_node.py" "$HOST:nooa_follow/"
  ssh "$HOST" 'docker exec nooa-follow pkill -INT -f ui_video_node.py || true; sleep 1
    docker exec -d -u 1000:1001 -e HOME=/tmp nooa-follow bash -c "source /opt/ros/humble/setup.bash && cd /work && python3 ui_video_node.py > /tmp/ui_video.log 2>&1"'
fi
scp -q "$TMP/$BTN" "$HOST:workspaces/isaac_ros-dev/nooa_follow_bt/$BTN"
ssh "$HOST" 'docker exec nooa-follow pkill -INT -f person_follower_node.py || true; sleep 2
  docker exec -d -u 1000:1001 -e HOME=/tmp nooa-follow bash -c "source /opt/ros/humble/setup.bash && source /work/ws/install/setup.bash && cd /work && python3 person_follower_node.py > /tmp/follower.log 2>&1"
  sleep 4; docker exec nooa-follow pgrep -f person_follower_node.py >/dev/null && echo "person_follower 重開了" || { echo "person_follower 沒起來，看 /tmp/follower.log" >&2; exit 4; }'
echo "車上跟隨程式 = $(git log --oneline -1 "$REF")（行為樹 $BTN）"
[[ $yolo_changed == 1 ]] && echo "⚠ start_yolo.sh 或 patch_*.py 跟車上不同：先跑 patch（python3 ~/nooa_follow/patch_yolo_rate.py ~/nooa_follow/ws/src/yolo_ros/yolo_ros/yolo_ros/yolo_node.py），再重開 YOLO（~/nooa_follow/start_yolo.sh stop && ... zed）"
exit 0

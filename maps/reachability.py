"""在地圖上檢查：車子（內切半徑 r）能不能從 home 開到每個地點。
未探索（205）照 Nav2 目前的設定當成可通行。

uv run python maps/reachability.py maps/5F/occupancy_map.yaml [r=0.33]
"""
import math, sys
from collections import deque
from pathlib import Path
import yaml
from PIL import Image

yml = Path(sys.argv[1]); R = float(sys.argv[2]) if len(sys.argv) > 2 else 0.33
meta = yaml.safe_load(yml.read_text())
im = Image.open(yml.parent / meta["image"]).convert("L"); W, H = im.size
res, (ox, oy, _) = meta["resolution"], meta["origin"]
occ = [v == 0 for v in im.get_flattened_data()]          # 0 = 障礙；205 / 254 都當可通行

# brushfire：每格記最近障礙的位置 → 近似歐式距離
near = [None] * (W * H); q = deque()
for i, o in enumerate(occ):
    if o: near[i] = (i % W, i // W); q.append(i)
while q:
    i = q.popleft(); c, r = i % W, i // W; nc, nr = near[i]
    for dc in (-1, 0, 1):
        for dr in (-1, 0, 1):
            cc, rr = c + dc, r + dr
            if 0 <= cc < W and 0 <= rr < H:
                j = rr * W + cc
                if near[j] is None or (cc-nc)**2 + (rr-nr)**2 < (cc-near[j][0])**2 + (rr-near[j][1])**2:
                    if near[j] is None or near[j] != (nc, nr):
                        old = near[j]; near[j] = (nc, nr)
                        if old is None or True: q.append(j)
dist = [math.hypot(i % W - n[0], i // W - n[1]) * res if n else 99 for i, n in enumerate(near)]

cell = lambda x, y: int((x - ox) / res) + int(H - (y - oy) / res) * W
places = yaml.safe_load(Path("robot/perceptor.yaml").read_text())["places"]
start = cell(places["home"]["x"], places["home"]["y"])
# 起點本身可能貼牆：先從起點往外找最近一個 >= R 的格子當出發點
if dist[start] < R:
    seen = {start}; q = deque([start]); s2 = None
    while q:
        i = q.popleft()
        if dist[i] >= R: s2 = i; break
        for j in (i+1, i-1, i+W, i-W):
            if 0 <= j < W*H and j not in seen and not occ[j]: seen.add(j); q.append(j)
    start = s2
seen = {start}; q = deque([start])
while q:
    i = q.popleft()
    for j in (i+1, i-1, i+W, i-W, i+W+1, i+W-1, i-W+1, i-W-1):
        if 0 <= j < W*H and j not in seen and dist[j] >= R: seen.add(j); q.append(j)
print(f"{yml.name}  r={R}  可到達面積 {len(seen)*res*res:.1f} m²")
for n, p in places.items():
    i = cell(p["x"], p["y"])
    print(f"  {n:12s} 離障礙 {dist[i]:.2f} m  從 home 開得到: {'✅' if i in seen else '❌'}")

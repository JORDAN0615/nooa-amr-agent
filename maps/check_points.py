"""檢查候選地點：是否在探索過的空地、離最近障礙物 / 未探索區多遠；不合格就找最近的安全點。

uv run python maps/check_points.py maps/5F "home:1.02,-0.31" "office:-10,10" ...
"""
import math, sys
from pathlib import Path
import yaml
from PIL import Image

folder = Path(sys.argv[1])
meta = yaml.safe_load((folder / "occupancy_map.yaml").read_text())
im = Image.open(folder / meta["image"]).convert("L")
W, H = im.size
res, (ox, oy, _) = meta["resolution"], meta["origin"]
px = im.load()
CLEAR = float(__import__("os").environ.get("CLEAR", 0.5))   # 至少離障礙物 / 未探索區這麼遠（公尺）

def cell(x, y):
    return int((x - ox) / res), int(H - (y - oy) / res)

def to_xy(c, r):
    return ox + (c + 0.5) * res, oy + (H - 1 - r + 0.5) * res

def clearance(c, r, kind, limit=3.0):
    """到最近 kind 格子的距離（公尺），搜尋上限 limit。kind: 'occ'(0) 或 'unk'(205)。"""
    target = 0 if kind == "occ" else 205
    n = int(limit / res)
    best = limit
    for dr in range(-n, n + 1):
        for dc in range(-n, n + 1):
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and px[cc, rr] == target:
                best = min(best, math.hypot(dr, dc) * res)
    return best

def ok(c, r):
    return px[c, r] == 254 and clearance(c, r, "occ", CLEAR + 0.05) >= CLEAR and clearance(c, r, "unk", CLEAR + 0.05) >= CLEAR

for arg in sys.argv[2:]:
    name, xy = arg.split(":")
    x, y = (float(v) for v in xy.split(","))
    c, r = cell(x, y)
    v = px[c, r] if 0 <= c < W and 0 <= r < H else None
    kind = {254: "空地", 0: "障礙物", 205: "未探索"}.get(v, f"值{v}")
    occ, unk = clearance(c, r, "occ"), clearance(c, r, "unk")
    line = f"{name:8s} ({x:6.2f},{y:6.2f}) {kind}  離障礙 {occ:.2f} m  離未探索 {unk:.2f} m"
    if ok(c, r):
        print(line + "  ✅")
        continue
    # 往外一圈一圈找最近的合格點
    found = None
    for rad in range(1, int(3.0 / res)):
        cands = [(c + dc, r + dr) for dr in range(-rad, rad + 1) for dc in range(-rad, rad + 1)
                 if max(abs(dr), abs(dc)) == rad and 0 <= r + dr < H and 0 <= c + dc < W]
        good = [p for p in cands if ok(*p)]
        if good:
            found = min(good, key=lambda p: math.hypot(p[0] - c, p[1] - r))
            break
    if found:
        fx, fy = to_xy(*found)
        print(line + f"  ❌ → 最近安全點 ({fx:.2f}, {fy:.2f})，移動 {math.dist((x, y), (fx, fy)):.2f} m，"
              f"離障礙 {clearance(*found, 'occ'):.2f} m")
    else:
        print(line + "  ❌ 3 m 內找不到安全點")

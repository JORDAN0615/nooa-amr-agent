"""把 ROS 佔據地圖（png + yaml）畫成有 map 座標格線的圖，方便挑地點。

uv run python maps/render_grid.py maps/5F --robot 1.02,-0.31,-113
輸出：<地圖資料夾>/map_grid.png
"""
import argparse
import math
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

SCALE = 3           # 每個地圖像素放大幾倍
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
CJK_FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--robot", help="x,y,yaw_deg：在圖上標出車子目前位置")
    ap.add_argument("--places", help="perceptor.yaml：把 places 畫上去")
    ap.add_argument("--out", default="map_grid.png")
    ap.add_argument("--map", default="occupancy_map.yaml", help="資料夾裡要畫的 yaml")
    a = ap.parse_args()
    folder = Path(a.folder)
    meta = yaml.safe_load((folder / a.map).read_text())
    src = Image.open(folder / meta["image"]).convert("L")
    res, (ox, oy, _) = meta["resolution"], meta["origin"]
    W, H = src.size

    # 只保留有探索過的範圍（非 205），四周留 1.5 m
    known = [(c, r) for r in range(H) for c in range(W) if src.getpixel((c, r)) != 205]
    pad = int(1.5 / res)
    c0, c1 = max(0, min(c for c, _ in known) - pad), min(W, max(c for c, _ in known) + pad)
    r0, r1 = max(0, min(r for _, r in known) - pad), min(H, max(r for _, r in known) + pad)

    # 上色：探索過的空地白、障礙黑、未探索淡灰
    color = {254: (255, 255, 255), 0: (30, 30, 30), 205: (215, 215, 215)}
    crop = src.crop((c0, r0, c1, r1))
    img = Image.new("RGB", crop.size)
    img.putdata([color.get(v, (255, 255, 255) if v > 205 else (30, 30, 30)) for v in crop.get_flattened_data()])
    img = img.resize((crop.width * SCALE, crop.height * SCALE), Image.NEAREST)

    margin = 60
    canvas = Image.new("RGB", (img.width + 2 * margin, img.height + 2 * margin + 40), (250, 250, 250))
    canvas.paste(img, (margin, margin))
    d = ImageDraw.Draw(canvas)
    f, fs, fb = ImageFont.truetype(FONT, 16), ImageFont.truetype(FONT, 13), ImageFont.truetype(CJK_FONT, 18)

    def to_px(x, y):
        """map 座標 → 畫布像素。地圖 png 第 0 列是最上面（y 最大）。"""
        col = (x - ox) / res - c0
        row = (H - (y - oy) / res) - r0
        return margin + col * SCALE, margin + row * SCALE

    x_min, y_max = ox + c0 * res, oy + (H - r0) * res
    x_max, y_min = ox + c1 * res, oy + (H - r1) * res

    # 格線：每 1 m 細線，每 5 m 粗線 + 標籤
    for xi in range(math.ceil(x_min), math.floor(x_max) + 1):
        px, _ = to_px(xi, 0)
        major = xi % 5 == 0
        d.line([(px, margin), (px, margin + img.height)],
               fill=(120, 150, 220) if major else (200, 215, 240), width=2 if major else 1)
        if major:
            for yy in (margin - 22, margin + img.height + 6):
                d.text((px, yy), f"x={xi}", fill=(40, 70, 160), font=f, anchor="mt" if yy > margin else "mt")
    for yi in range(math.ceil(y_min), math.floor(y_max) + 1):
        _, py = to_px(0, yi)
        major = yi % 5 == 0
        d.line([(margin, py), (margin + img.width, py)],
               fill=(120, 150, 220) if major else (200, 215, 240), width=2 if major else 1)
        if major:
            d.text((margin - 6, py), f"y={yi}", fill=(40, 70, 160), font=f, anchor="rm")
            d.text((margin + img.width + 6, py), f"y={yi}", fill=(40, 70, 160), font=f, anchor="lm")

    # 原點與軸向
    px, py = to_px(0, 0)
    d.line([(px, py), (px + 45, py)], fill=(220, 40, 40), width=4)
    d.line([(px, py), (px, py - 45)], fill=(30, 150, 50), width=4)
    d.text((px + 48, py), "+x", fill=(220, 40, 40), font=f, anchor="lm")
    d.text((px, py - 48), "+y", fill=(30, 150, 50), font=f, anchor="mb")
    d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(0, 0, 0))
    d.text((px - 8, py + 8), "(0,0)", fill=(0, 0, 0), font=fs, anchor="rt")

    # 車子目前位置
    if a.robot:
        rx, ry, ryaw = (float(v) for v in a.robot.split(","))
        px, py = to_px(rx, ry)
        t = math.radians(ryaw)
        d.ellipse([px - 9, py - 9, px + 9, py + 9], fill=(255, 140, 0), outline=(120, 60, 0), width=2)
        d.line([(px, py), (px + 30 * math.cos(t), py - 30 * math.sin(t))], fill=(255, 140, 0), width=4)
        d.text((px + 12, py + 10), f"robot ({rx:.2f}, {ry:.2f}, {ryaw:.0f}°)", fill=(150, 70, 0), font=fs)

    if a.places:
        places = yaml.safe_load(Path(a.places).read_text())["places"]
        for name, p in places.items():
            px, py = to_px(p["x"], p["y"])
            t = math.radians(p["yaw"])
            d.ellipse([px - 10, py - 10, px + 10, py + 10], fill=(200, 30, 120), outline=(90, 0, 50), width=2)
            d.line([(px, py), (px + 32 * math.cos(t), py - 32 * math.sin(t))], fill=(200, 30, 120), width=5)
            label = f"{name} ({p['x']}, {p['y']}, {p['yaw']}°)"
            tw = d.textlength(label, font=f)
            d.rectangle([px + 12, py - 26, px + 18 + tw, py - 6], fill=(255, 255, 255))
            d.text((px + 15, py - 16), label, fill=(120, 0, 60), font=f, anchor="lm")

    legend = "白 = 探索過的空地　黑 = 障礙物　灰 = 未探索（Nav2 會當成可通行，不要選在灰色區）　格線 1 m，粗線 5 m"
    d.text((margin, canvas.height - 30), legend, fill=(60, 60, 60), font=fb)
    out = folder / a.out
    canvas.save(out)
    print(out, canvas.size, f"x {x_min:.1f}..{x_max:.1f}  y {y_min:.1f}..{y_max:.1f}")


if __name__ == "__main__":
    main()

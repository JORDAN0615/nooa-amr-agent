"""產生一張有標準答案的測試場景（彩色 + 灰階模擬 IR）。"""
import json
from PIL import Image, ImageDraw

W, H = 1280, 720
img = Image.new("RGB", (W, H), (200, 200, 195))
d = ImageDraw.Draw(img)
d.polygon([(0, 330), (W, 330), (W, H), (0, H)], fill=(150, 145, 135))   # 地板
d.rectangle([0, 0, W, 330], fill=(225, 225, 220))                        # 牆
for x in range(80, W, 260):                                              # 牆上的線條
    d.line([(x, 0), (x, 330)], fill=(205, 205, 200), width=3)

truth = {}
def box(name, bb, color):
    d.rectangle(bb, fill=color, outline=(40, 40, 40), width=3)
    truth[name] = bb

box("red box", (140, 430, 300, 560), (200, 40, 40))
box("green box", (900, 380, 1010, 470), (50, 150, 60))
# 藍色圓桶
d.ellipse((520, 400, 640, 440), fill=(40, 70, 180)); d.rectangle((520, 420, 640, 560), fill=(40, 70, 180))
d.ellipse((520, 540, 640, 580), fill=(30, 55, 150)); truth["blue barrel"] = (520, 400, 640, 580)
# 黃色三角錐
d.polygon([(1130, 420), (1090, 600), (1170, 600)], fill=(240, 200, 30), outline=(40, 40, 40))
truth["yellow traffic cone"] = (1090, 420, 1170, 600)
# 椅子（側面）
c = (60, 60, 60)
d.rectangle((740, 470, 840, 485), fill=c)          # 座墊
d.rectangle((825, 370, 840, 485), fill=c)          # 椅背
d.line([(745, 485), (745, 600)], fill=c, width=8)  # 椅腳
d.line([(835, 485), (835, 600)], fill=c, width=8)
truth["chair"] = (740, 370, 840, 600)

img.save("vlm_test/scene_rgb.png")
img.convert("L").convert("RGB").save("vlm_test/scene_gray.png")
json.dump({k: list(v) for k, v in truth.items()}, open("vlm_test/truth.json", "w"), indent=1)
print({k: ((v[0]+v[2])//2, (v[1]+v[3])//2) for k, v in truth.items()})

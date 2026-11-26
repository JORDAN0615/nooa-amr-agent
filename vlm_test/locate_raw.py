"""直接呼叫 OpenAI 相容 API：請模型框出物體，跟標準答案比對。"""
import base64, json, math, re, sys, time
import httpx

URL = "http://172.17.5.206:8080/v1/chat/completions"
truth = json.load(open("vlm_test/truth.json"))
queries = list(truth) + ["forklift"]

def ask(img_path, obj, coord):
    b64 = base64.b64encode(open(img_path, "rb").read()).decode()
    unit = ("pixel coordinates of this 1280x720 image" if coord == "px"
            else "coordinates normalized to 0-1000 (x and y each from 0 to 1000)")
    prompt = (f"Find the {obj} in the image. Reply with JSON only: "
              f'{{"found": true/false, "bbox": [x1, y1, x2, y2]}} using {unit}. '
              "If it is not in the image, found=false and bbox=null.")
    t = time.time()
    r = httpx.post(URL, timeout=120, json={"model": "deepseek-v4.1-flash", "temperature": 0, "max_tokens": 300,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt}]}]})
    txt = r.json()["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", txt, re.S)
    return (json.loads(m.group(0)) if m else {"raw": txt}), time.time() - t

for img in ["vlm_test/scene_rgb.png", "vlm_test/scene_gray.png"]:
    for coord in ["px", "norm"]:
        print(f"\n## {img.split('/')[-1]}  座標={coord}")
        for obj in queries:
            ans, dt = ask(img, obj, coord)
            if obj not in truth:
                print(f"  {obj:20s} found={ans.get('found')}  ({dt:.1f}s)  {'✅' if ans.get('found') is False else '❌'}")
                continue
            bb = ans.get("bbox")
            if not ans.get("found") or not bb:
                print(f"  {obj:20s} 沒找到 ❌ {ans}"); continue
            if coord == "norm":
                bb = [bb[0]*1.28, bb[1]*0.72, bb[2]*1.28, bb[3]*0.72]
            cx, cy = (bb[0]+bb[2])/2, (bb[1]+bb[3])/2
            t = truth[obj]; tx, ty = (t[0]+t[2])/2, (t[1]+t[3])/2
            inside = t[0] <= cx <= t[2] and t[1] <= cy <= t[3]
            print(f"  {obj:20s} 中心=({cx:4.0f},{cy:4.0f}) 正解=({tx:4.0f},{ty:4.0f}) 誤差={math.dist((cx,cy),(tx,ty)):4.0f}px "
                  f"{'✅ 在物體上' if inside else '❌ 不在物體上'}  ({dt:.1f}s)")

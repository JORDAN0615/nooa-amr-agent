"""用 NOOA 的 Predict + 圖片參數做同一件事：結構化輸出，格式錯會自動重試。

uv run python vlm_test/locate_nooa.py "red box"
"""
import asyncio, json, math, os, sys

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPSEEK_KEY", "not-needed")

from pydantic import BaseModel, Field
from nooa import Agent, Image, strategy
from nooa.strategies import PredictStrategy
from nooa.unifiedllm import get_llm_client


class Target(BaseModel):
    found: bool
    bbox: list[float] | None = Field(None, description="[x1, y1, x2, y2] in pixels of the given image")
    reason: str


class VisualTargeter(Agent):
    """You locate objects in robot camera images."""

    @strategy(PredictStrategy())
    async def locate(self, image: Image, target: str, width: int, height: int) -> Target:
        """Find `target` in `image` (width x height pixels). Return its bounding box in pixels.
        If it is not visible, found=false and bbox=null; never guess."""
        ...


async def main(objs, path="vlm_test/scene_rgb.png"):
    truth = json.load(open("vlm_test/truth.json"))
    llm = get_llm_client("deepseek")
    try:
        img = Image.from_file(path)
        print("##", path)
        for obj in objs:
            t = await VisualTargeter(llm=llm).locate(img, obj, 1280, 720)
            line = f"{obj:20s} {t.model_dump()}"
            key = TRUTH_ALIAS.get(obj, obj)
            if t.found and t.bbox and key in truth:
                cx, cy = (t.bbox[0]+t.bbox[2])/2, (t.bbox[1]+t.bbox[3])/2
                g = truth[key]
                line += f"  誤差={math.dist((cx,cy),((g[0]+g[2])/2,(g[1]+g[3])/2)):.0f}px"
            print(line)
    finally:
        await llm.aclose()

TRUTH_ALIAS = {"box on the left": "red box", "small box on the right": "green box", "barrel": "blue barrel",
               "cone": "yellow traffic cone"}

async def all_tests():
    await main(["red box", "green box", "blue barrel", "yellow traffic cone", "chair", "forklift"])
    await main(list(TRUTH_ALIAS) + ["chair", "forklift"], "vlm_test/scene_gray.png")

if sys.argv[1:]:
    asyncio.run(main(sys.argv[1:]))
else:
    asyncio.run(all_tests())

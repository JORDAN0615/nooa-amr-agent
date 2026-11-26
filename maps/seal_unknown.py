"""最小改動封邊界：只把未探索（205）改成障礙（0），其他像素完全不動。

uv run python maps/seal_unknown.py maps/5F/occupancy_map.yaml maps/5F/occupancy_map_sealed_20261126
"""
import sys
from pathlib import Path
import yaml
from PIL import Image

src_yaml, out_stem = Path(sys.argv[1]), Path(sys.argv[2])
meta = yaml.safe_load(src_yaml.read_text())
im = Image.open(src_yaml.parent / meta["image"]).convert("L")
out = im.point(lambda v: 0 if v == 205 else v)
out.save(out_stem.with_suffix(".png"))
meta["image"] = out_stem.with_suffix(".png").name
out_stem.with_suffix(".yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
n = sum(1 for v in im.get_flattened_data() if v == 205)
print(f"sealed {n} unexplored cells -> {out_stem.with_suffix('.png')}")

"""bake_lightmap's retries, with the bakes played by numbers: python3 interop/web/test_bake_retry.py (needs numpy)"""
import ast
import math
import os
import sys
from types import SimpleNamespace as NS

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import bake_checks  # noqa: E402

tree = ast.parse(open(os.path.join(here, "blend_to_web.py")).read())
code = compile(ast.Module([n for n in tree.body if getattr(n, "name", "") == "bake_lightmap"], []), "bake_lightmap", "exec")


def run(lost):
    """Bake a flat 0.5 light; `lost(n, device, samples)` says whether bake n comes back black. Returns light, bakes."""
    bakes, cycles = [], NS(device="GPU", seed=0)

    def bake(kind, img, objs, samples, pass_filter=None):
        black = lost(len(bakes), cycles.device, samples)
        bakes.append((cycles.device, samples, cycles.seed))
        img[..., :3], img[..., 3] = 0 if black else 0.5, 1

    g = dict(math=math, np=np, os=os, Passes=bake_checks.Passes, bake_checks=bake_checks, ATLAS=64, LM_SAMPLES=44, LM_SEED=0,
             BAKE_DEVICE=None, LM_DENOISE=False, OUT="", sc=NS(cycles=cycles), unkey=lambda p: None, note=lambda t: None,
             new_image=lambda name, f: np.zeros((64, 64, 4), np.float32), bake=bake, pixels=lambda img: img,
             fill_gaps=lambda a, c: a, bpy=NS(data=NS(images=NS(remove=lambda i: None))))
    g["math"] = NS(ceil=lambda x: 4 if x < 1e-2 else math.ceil(x))  # a small page, baked in four passes all the same
    exec(code, g)
    irr, full, normals = g["bake_lightmap"](None, "_0", False)
    assert np.allclose(irr, 0.5), irr.mean()
    return bakes


assert run(lambda *a: False) == [("GPU", 11, i) for i in range(4)]
# One lost pass: four quarters on the GPU, seeds of their own, nothing on the CPU.
b = run(lambda n, device, samples: n == 1)
assert [x[:2] for x in b] == [("GPU", 11)] * 2 + [("GPU", 3)] * 4 + [("GPU", 11)] * 2 and len({x[2] for x in b[2:6]} | {0, 1, 2, 3}) == 8
# A quarter lost now and then is baked again by itself.
assert [x[:2] for x in run(lambda n, d, s: n in (1, 3))].count(("GPU", 3)) == 5
# A GPU that loses everything after the first pass: the CPU does the rest.
b = run(lambda n, device, samples: n and device == "GPU")
assert [x[0] for x in b].count("CPU") == 3
print("bake retry ok")

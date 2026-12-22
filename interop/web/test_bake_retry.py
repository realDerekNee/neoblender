"""The retries of bake_lightmap and bake_page, with the bakes played by numbers: python3 interop/web/test_bake_retry.py (needs numpy)"""
import ast
import math
import os
import sys
from types import SimpleNamespace as NS

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import bake_checks  # noqa: E402
from light_pits import pits  # noqa: E402

tree = ast.parse(open(os.path.join(here, "blend_to_web.py")).read())
code = compile(ast.Module([n for n in tree.body if getattr(n, "name", "") in ("bake_lightmap", "bake_page")], []), "bakes", "exec")


def run(lost, reported=False):
    """Bake a flat 0.5 light; `lost(n, device, samples)` says whether bake n comes back black. Returns the bakes."""
    bakes, cycles = [], NS(device="GPU", seed=0)

    def bake(kind, img, objs, samples, pass_filter=None):
        black = lost(len(bakes), cycles.device, samples)
        bakes.append((cycles.device, samples, cycles.seed))
        img[..., :3], img[..., 3] = 0 if black else 0.5, 1
        return black and reported

    g = dict(math=math, np=np, os=os, Passes=bake_checks.Passes, bake_checks=bake_checks, ATLAS=64, LM_SAMPLES=44, LM_SEED=0,
             BAKE_DEVICE=None, LM_DENOISE=False, OUT="", sc=NS(cycles=cycles), unkey=lambda p: None, note=lambda t: None,
             new_image=lambda name, f: np.zeros((64, 64, 4), np.float32), bake=bake, pixels=lambda img: img,
             fill_gaps=lambda a, c: a, pits=pits, bpy=NS(data=NS(images=NS(remove=lambda i: None))))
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


def page(lost, reported=False, empty=False):
    """One page of the materials: which devices baked it, and whether it came back with something on it."""
    used, cycles = [], NS(device="GPU")

    def bake(kind, img, objs, samples, **kw):
        gone = lost(len(used), cycles.device)
        used.append(cycles.device)
        img[..., :3] = 0 if empty else 0.3 if gone and reported else 0 if gone else 0.5
        return gone and reported

    g = dict(sc=NS(cycles=cycles), new_image=lambda name, f, fill: np.zeros((8, 8, 4), np.float32), bake=bake,
             pixels=lambda img: img, note=lambda t: None, bpy=NS(data=NS(images=NS(remove=lambda i: None))))
    exec(code, g)
    out = g["bake_page"]("EMIT", "nb_emission", None, 4)
    assert cycles.device == "GPU"
    return used, float(out[0, 0, 0])


assert page(lambda n, d: False) == (["GPU"], 0.5)
assert page(lambda n, d: n == 0) == (["GPU", "GPU"], 0.5)
assert page(lambda n, d: d == "GPU") == (["GPU", "GPU", "CPU"], 0.5)
assert page(lambda n, d: n == 0, reported=True) == (["GPU", "GPU"], 0.5)  # partly baked, and Cycles said so
assert page(lambda n, d: False, empty=True) == (["GPU", "GPU", "CPU"], 0.0)  # nothing emits: the CPU's word on it
assert run(lambda n, d, s: n == 1, reported=True) == run(lambda n, d, s: n == 1)

# What Cycles prints reaches the log all the same, and its error is noticed whichever stream it comes by.
r, w = os.pipe()
keep = os.dup(2)
os.dup2(w, 2)
with bake_checks.GpuErrors() as quiet:
    os.write(2, b"Info: Baking map saved\n")
with bake_checks.GpuErrors() as gpu:
    os.write(2, b"cycles | ERROR Command buffer not completed. status = 5.\n")
os.dup2(keep, 2)
os.close(w)
assert (quiet.lost, gpu.lost) == (False, True)
assert os.read(r, 1000).count(b"\n") == 2
print("bake retry ok")

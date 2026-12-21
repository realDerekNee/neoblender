"""Offline native-resolution detail comparisons. No renderer imports this module."""
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


REGIONS = Path(__file__).with_name("detail_regions.json")
EXTRA = Path(__file__).with_name("detail_extra.json")
EXTRA_SHA256 = "b933f51e74981d6b63e718b0cdef6d9b8556c8d6a6bb719264a9729efb99e666"
PLAN_SHA256 = "d465a6fa52d802094d5d675d25e2bb3f5fe558b6e3a679ae0fa765744a348ac6"


def registered(source, size, seed):
    data = REGIONS.read_bytes()
    if hashlib.sha256(data).hexdigest() != PLAN_SHA256:
        raise ValueError("detail plan changed")
    plan = json.loads(data)
    found = [item for item in plan["scenes"].values() if item["source"] == source]
    if not found:
        return None
    entry, = found
    if list(size) != entry["res"] or seed not in plan["timing_seeds"]:
        raise ValueError("unregistered detail resolution or timing seed")
    w, h = size
    dx, dy = plan["width"], plan["height"]
    rects = []
    for title, x, y in entry["boxes"]:
        if not (0 <= x < x + dx <= w and 0 <= y < y + dy <= h):
            raise ValueError("detail crop outside image")
        rects.append((title, (x, y, x + dx, y + dy)))
    if len(rects) != 3 or len({xy for _, xy in rects}) != 3:
        raise ValueError("three distinct detail crops required")
    data = EXTRA.read_bytes()
    if hashlib.sha256(data).hexdigest() != EXTRA_SHA256:
        raise ValueError("supplementary detail plan changed")
    extra = json.loads(data)
    title, x, y = extra["scenes"][source]["box"]
    if (extra["base"] != PLAN_SHA256 or not (0 <= x <= w - dx and 0 <= y <= h - dy)
            or any(x < r and x + dx > l and y < b and y + dy > t for _, (l, t, r, b) in rects)):
        raise ValueError("supplementary crop out of bounds or overlapping")
    rects.append((title, (x, y, x + dx, y + dy)))
    return rects


def edge_pass(n, c, energy):
    """Cycles minus two percentage points OR 90% of reference. Exact signed dot products."""
    if energy <= 0:
        return None
    return 50 * (c - n) <= energy or 10 * n >= 9 * energy


def sharpness(neo, cycles, reference):
    """Project signed, one-pixel RGB differences onto the same reference edges."""
    n = c = energy = 0
    for axis in (0, 1):
        dn, dc, dr = (np.diff(img.astype(np.int32, copy=False), axis=axis)
                      for img in (neo, cycles, reference))
        n += int((dn * dr).sum(dtype=np.int64))
        c += int((dc * dr).sum(dtype=np.int64))
        energy += int((dr * dr).sum(dtype=np.int64))
    # A flat target cannot certify retention. Never award a perfect score for 0/0.
    return dict(neo_dot=n, cycles_dot=c, reference_dot=energy,
                neo_projection=n / energy if energy else None,
                cycles_projection=c / energy if energy else None,
                projection_threshold=min(0.9, c / energy - 0.02) if energy else None,
                sharpness_pass=edge_pass(n, c, energy))


def projection_label(value):
    return "n/a" if value is None else f"{100 * value:.2f}%"


def compare(source, size, seed, neo, cycles, reference, sheet=None):
    """Score each box separately. Compare integer sums of squares before rounding."""
    rects = registered(source, size, seed)
    if rects is None:
        return dict(passed=False, reason="no pre-registered regions", boxes=[])
    images = []
    hashes = {}
    for key, path in (("neo", neo), ("cycles", cycles), ("reference", reference)):
        with Image.open(path) as im:
            if im.size != tuple(size) or im.mode != "RGB" or im.format != "PNG":
                raise ValueError("expected full-resolution display RGB PNG")
            images.append(im.copy())
        hashes[key] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    boxes = []
    for title, xy in rects:
        a, b, ref = [np.asarray(im.crop(xy), np.int32) for im in images]
        n, c = [int(np.square(rgb - ref).sum(dtype=np.int64)) for rgb in (a, b)]
        edges = sharpness(a, b, ref)
        # No edges to retain in an exactly reproduced constant patch.
        flat_exact = edges["reference_dot"] == 0 and n == 0
        boxes.append(dict(title=title, xyxy=xy, neo_sse=n, cycles_sse=c,
                          neo_rmse=math.sqrt(n / ref.size), cycles_rmse=math.sqrt(c / ref.size),
                          rmse_pass=n <= c, flat_exact=flat_exact, **edges,
                          passed=n <= c and (flat_exact or edges["sharpness_pass"] is True)))
    if sheet is not None:
        x, y, x1, y1 = rects[0][1]
        w, h = x1 - x, y1 - y
        result = Image.new("RGB", (3 * (w + 4) - 4, len(rects) * (h + 26)), "#181a20")
        text = ImageDraw.Draw(result)
        for i, row in enumerate(boxes):
            pos = i * (h + 26)
            labels = [f"Neo {row['neo_rmse']:.4f}   {projection_label(row['neo_projection'])}",
                      f"Cycles {row['cycles_rmse']:.4f}   {projection_label(row['cycles_projection'])}",
                      f"Reference    seed {seed}    box {i+1}"]
            for j, (im, label) in enumerate(zip(images, labels)):
                text.text((j * (w + 4) + 4, pos + 5), label, fill="white")
                result.paste(im.crop(row["xyxy"]), (j * (w + 4), pos + 26))
        result.save(sheet)
    return dict(passed=all(r["passed"] for r in boxes), boxes=boxes, png_sha256=hashes,
                metric="rgb8-adjacent-projection-v2", projection_margin=0.02,
                absolute_projection=0.9, flat_policy="exact-match",
                plan_sha256=PLAN_SHA256, extra_sha256=EXTRA_SHA256, seed=seed, source=source)


def evaluate(blender, blend, ref, refrow, dest, result):
    """Called after all pair clocks have stopped. Use this host's linear reference."""
    controls = refrow["transport"]
    source, seed = result["source_sha256"], result["seed"]
    if registered(source, controls["res"], seed) is None:
        return dict(passed=False, reason="no pre-registered regions", boxes=[])
    display = dest / "reference-display.png"
    job = dict(blend=str(blend), controls=controls, version=refrow["version"], out=str(display),
               sources=[[str(ref / f"256-{r['seed']}.rgb"), r["rgb_sha256"]] for r in refrow["rows"]])
    cmd = [blender, "-b", "--factory-startup", "-Y", "-t", "6", "--python-exit-code", "1",
           "-P", Path(__file__).with_name("display_reference.py"), "--", json.dumps([job])]
    log = dest / "display.log"
    with log.open("x") as stream:
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
    receipt, = [json.loads(line[8:]) for line in log.read_text().splitlines() if line.startswith("DISPLAY ")]
    if receipt["linear_sha256"] != result["ref"]:
        raise ValueError("different reference for linear and detail scores")
    detail = compare(source, controls["res"], seed, dest / "2.png", dest / f"32-{seed}.png",
                     display, dest / "details.png")
    if receipt["png_sha256"] != detail["png_sha256"]["reference"]:
        raise ValueError("changed display reference")
    return detail

"""Compare lossless display pixels against a fresh Blender + ordinary IR per edit."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def pixels(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGBA"))


def difference(a, b):
    if a.shape != b.shape:
        raise ValueError("different film sizes")
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.uint8)
    return int(diff.max()), int(np.any(diff != 0, axis=-1).sum()), diff


def compare(root, refs, dest, scene, original=None, *, quiet=False):
    original = original or root
    base = json.loads((original / "neo.json").read_text())
    live = json.loads((root / "live.json").read_text())
    if (base.get("direct") or base["edits"] or base["name"] != scene or base["device"] != "metal"
            or not base["agx_exact"] or base["seeds"] != [base["seed"]]):
        raise ValueError("expected ordinary full export and exact AgX")

    def compatible(row):
        return all(row[k] == base[k] for k in ("seeds", "width", "agx_exact", "denoiser", "device"))

    kinds = [op["kind"] for op in live["sequence"]]
    if kinds not in (["material", "light", "camera", "object"], ["topology", "node"]):
        raise ValueError("unexpected edit suite")
    n = len(kinds)
    targets = list(range(1, n+1)) + list(reversed(range(n)))
    if not live["frames"] or len(live["frames"]) != 2*n*live["repeat"]:
        raise ValueError("expected complete edit and reverse sweeps")
    versions = [pixels(original / "neo.png")] + [pixels(refs / f"full{i}.png") for i in range(1, n+1)]
    for i in range(1, n+1):
        full = json.loads((refs / f"full{i}.json").read_text())
        if (full["edits"] != live["sequence"][:i] or full.get("direct")
                or not compatible(full) or any(full[k] != base[k] for k in ("name", "seed", "spp", "height"))):
            raise ValueError("wrong reference or settings")
    for tag in (("warm", "live") if n == 4 else ("live",)):
        run = json.loads((root / f"{tag}.json").read_text())
        if (not run["cache_hit"] or not compatible(run["first"] if tag == "live" else run)
                or any(run[k] != base[k] for k in ("name", "seed", "spp", "height"))):
            raise ValueError("changed sample budget")
        if difference(versions[0], pixels(root / f"{tag}.png"))[0]:
            raise ValueError(f"{tag} first frame differs from full capture")
    previous = versions[0]
    results = []
    for i, row in enumerate(live["frames"]):
        step = i % len(targets)
        target = targets[step]
        expected = versions[target]
        actual = pixels(root / f"edit{i}.png")
        peak, changed, diff = difference(actual, expected)
        _, touched, _ = difference(previous, actual)
        previous = actual
        kind = row["edit"]["kind"]
        op = min(step, 2*n-1-step)
        if (i != row["index"] or kind != live["sequence"][op]["kind"]
                or (step < n and row["edit"] != live["sequence"][op])
                or (step >= n and n == 2 and row["edit"] != dict(live["sequence"][op], undo=True))):
            raise ValueError("wrong ordered edit sequence")
        if row["device"] != "metal" or row["denoiser"] != base["denoiser"]:
            raise ValueError("different rendering path")
        results.append(dict(row, reference=target, max_error=peak, different=changed,
                            changed_by_edit=touched, sha256=hashlib.sha256(actual).hexdigest(),
                            full_sha256=hashlib.sha256(expected).hexdigest()))
        if i < n or changed:
            delta = np.maximum(diff[:, :, :3], diff[:, :, 3:])
            Image.fromarray(delta).save(dest / f"{scene}-{kind}-{i}-diff.png")
    (dest / f"{scene}.json").write_text(json.dumps(results, indent=2))
    if quiet:
        return results
    for op in kinds:
        rows = [r for r in results if r["edit"]["kind"] == op]
        print(scene, op, "median", round(median(r["edit_to_png_ms"] for r in rows), 2),
              "max", round(max(r["edit_to_png_ms"] for r in rows), 2),
              "different", max(r["different"] for r in rows),
              "edit impact", min(r["changed_by_edit"] for r in rows))
    return results


def sheet(root, refs, dest, scene, rows):
    w, h = pixels(root / "live.png").shape[1::-1]
    n = len({r["edit"]["kind"] for r in rows})
    pad, top = 14, 60
    im = Image.new("RGB", (w*3 + 4*pad, top + (h+50)*n), "#12191f")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    for j, label in enumerate(("Blender delta + Neo", "Full re-export + Neo", "Absolute error (8-bit, 1x)")):
        d.text((pad + j * (w+pad), 14), label, font=font, fill="#edfbfc")
    for i, row in enumerate(rows[:n]):
        y = top + i * (h+50)
        op = row["edit"]["kind"]
        for j, file in enumerate((root / f"edit{i}.png", refs / f"full{i+1}.png", dest / f"{scene}-{op}-{i}-diff.png")):
            with Image.open(file) as pic:
                im.paste(pic, (pad+j*(w+pad), y))
        d.text((pad, y+h+6), f"{scene.title()}   /   {i+1}  {op}    +{row['edit_to_png_ms']:.1f} ms", font=font, fill="#83ddd4")
        d.text((2*pad+w, y+h+6), f"{row['changed_by_edit']:,} pixels changed by edit", font=font, fill="#c6ccdb")
        d.text((3*pad+2*w, y+h+6), f"{row['different']:,} different   /   max {row['max_error']}", font=font, fill="#eac98c")
    im.save(dest / f"{scene}-pixels.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("root", type=Path)
    p.add_argument("refs", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--original", type=Path, help="independent unedited ordinary IR run")
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    rows = compare(a.root, a.refs, a.dest, a.scene, a.original)
    sheet(a.root, a.refs, a.dest, a.scene, rows)
    if any(r["different"] or not r["changed_by_edit"] for r in rows):
        raise SystemExit("pixel mismatch or ineffective edit")

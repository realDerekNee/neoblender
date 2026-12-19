"""Independent score phase. Cycles data only enters through this module."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from composite import composite
from film import read_exr, write_exr
from PIL import Image, ImageDraw


def metrics(actual, ref):
    if actual.shape != ref.shape:
        raise ValueError(f"shape mismatch {actual.shape} != {ref.shape}")
    if not np.isfinite(actual).all() or not np.isfinite(ref).all():
        raise ValueError("nonfinite image")
    a, b = actual.astype(float), ref.astype(float)
    rmse = float(np.mean((a - b) ** 2) ** 0.5)
    norm = float(np.mean(b * b) ** 0.5)
    return {
        "n": a.size,
        "mean": float(a.mean()),
        "reference_mean": float(b.mean()),
        "mae": float(abs(a - b).mean()),
        "rmse": rmse,
        "nrmse": rmse / norm if norm else None,
        "maximum": float(abs(a - b).max()),
    }


def channel_scores(native, cycles):
    for name, b in sorted(cycles.items()):
        if name in ("Composite.Combined", ""):
            continue
        if name not in native:
            yield {"pass_name": name, "status": "missing"}
            continue
        a = native[name]
        if a.shape != b.shape:
            yield {"pass_name": name, "status": "shape mismatch"}
            continue

        def row(key, x, y, name=name):
            return dict(pass_name=name + key, status="compared", **metrics(x, y))

        if ".Crypto" in name:
            yield row(".weights", a[..., 1::2], b[..., 1::2])
            match = a[..., ::2].view(np.uint32) == b[..., ::2].view(np.uint32)
            visible = (a[..., 1::2] + b[..., 1::2]) > 0
            yield {
                "pass_name": name + ".id",
                "status": "bit comparison",
                "n": int(visible.sum()),
                "mismatch": float(1 - match[visible].mean()) if visible.any() else 0,
            }
        elif name.endswith((".Depth", ".Denoising Depth")):
            ma, mb = a < 1.0e9, b < 1.0e9
            yield row(".foreground", ma, mb)
            if (ma & mb).any():
                yield row(".overlap", a[ma & mb], b[ma & mb])
        else:
            yield row("", a, b)
            if name.endswith(".Combined"):
                yield row(".RGB", a[..., :3], b[..., :3])
                yield row(".A", a[..., 3:], b[..., 3:])


def composite_scores(name, actual, ref):
    # A large constant alpha can conceal an error in dark RGB.
    for suffix, axes in [("", slice(None)), (".RGB", slice(3)), (".A", slice(3, 4))]:
        if suffix == ".A" and ref.shape[-1] != 4:
            continue
        yield dict(pass_name=name + suffix, status="compared", **metrics(actual[..., axes], ref[..., axes]))


def rgb_distribution(actual, ref):
    """Locate sparse HDR errors without removing them from the score."""
    a, b = actual[..., :3].astype(float), ref[..., :3].astype(float)
    if a.ndim != 3 or a.shape != b.shape or a.shape[-1] != 3:
        raise ValueError("expected a matching RGB image pair")
    mse = np.mean((a - b) ** 2, axis=-1)
    total = mse.sum()
    count = (mse.size + 99) // 100
    largest = np.partition(mse.ravel(), -count)[-count:]
    y, x = np.unravel_index(mse.argmax(), mse.shape)
    hdr = np.maximum(a.max(axis=-1), b.max(axis=-1)) > 1.0
    return {
        "pixels": int(mse.size),
        "pixels_above_one_either": int(hdr.sum()),
        "actual_max": float(a.max()),
        "reference_max": float(b.max()),
        "worst_xy_from_top_left": [int(x), int(y)],
        "worst_actual": a[y, x].tolist(),
        "worst_reference": b[y, x].tolist(),
        "pixel_rmse_p50_p90_p99": np.percentile(np.sqrt(mse), [50, 90, 99]).tolist(),
        "top_1pct_count": count,
        "top_1pct_squared_error_share": float(largest.sum() / total) if total else None,
        "above_one_squared_error_share": float(mse[hdr].sum() / total) if total else None,
    }


def matte_scores(native, cycles):
    """Compare extraction by ID, even when two IDs exchange their coverage ranks."""
    groups = sorted({n[:-2] for n in cycles if ".Crypto" in n and n[-2:].isdigit()})
    for group in groups:
        names = sorted(n for n in cycles if n[:-2] == group and n[-2:].isdigit())
        if any(n not in native or cycles[n].shape != native[n].shape for n in names):
            continue

        def fields(images, names=names):
            data = np.concatenate([images[n] for n in names], axis=-1)
            return data[..., ::2].view(np.uint32), data[..., 1::2]

        actual, wa = fields(native)
        reference, wr = fields(cycles)
        # L1 distance of sparse per-pixel matte histograms. A wrong ID
        # with unchanged opacity counts as both a loss and a gain.
        delta = np.zeros(wa.shape[:2], np.float32)
        matched = np.zeros(wr.shape, bool)
        for i in range(wa.shape[-1]):
            mask = (actual[..., i : i + 1] == reference) & (wr > 0) & (wa[..., i : i + 1] > 0)
            delta += abs(wa[..., i] - (wr * mask).sum(axis=-1))
            matched |= mask
        delta += (wr * ~matched).sum(axis=-1)
        yield {
            "pass_name": group + ".extracted.L1",
            "status": "coverage by ID",
            "n": delta.size,
            "mae": float(delta.mean()),
            "maximum": float(delta.max()),
        }


def sheet(path, items):
    images = []
    for title, x in items:
        v = x[..., :3].clip(0)
        v = np.where(v < 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
        im = Image.fromarray(np.rint(v.clip(0, 1) * 255).astype("uint8"))
        images.append((title, im))
    w, h = images[0][1].size
    k = max(1, 384 // w)
    panel = Image.new("RGB", ((w * k + 8) * len(items) + 8, h * k + 42), (28, 29, 33))
    draw = ImageDraw.Draw(panel)
    for i, (title, im) in enumerate(images):
        x = 8 + i * (w * k + 8)
        draw.text((x, 9), title, fill="white")
        panel.paste(im.resize((w * k, h * k), Image.Resampling.NEAREST), (x, 34))
    panel.save(path)


def score(folder, native=None):
    g = json.loads((folder / "graph.json").read_text())
    cycles = read_exr(folder / "cycles.exr")
    ref = read_exr(folder / "blender.exr")[""]
    seen = Counter()
    replay = composite(g, cycles, seen)
    write_exr(folder / "replay.exr", {"Composite.Combined": replay})
    rows = list(composite_scores("Composite.same-input", replay, ref))
    diagnostics = {"Composite.same-input": rgb_distribution(replay, ref)}
    items = [
        ("Blender composite", ref),
        ("Neo graph / Cycles inputs", replay),
        ("Graph-only error x4", abs(ref - replay) * 4),
    ]
    if native:
        out = read_exr(native)
        rows.extend(channel_scores(out, cycles))
        rows.extend(matte_scores(out, cycles))
        full = out["Composite.Combined"]
        rows.extend(composite_scores("Composite.native", full, ref))
        diagnostics["Composite.native"] = rgb_distribution(full, ref)
        items.insert(0, ("Neo Metal + Neo graph", full))
        items.insert(2, ("End-to-end error x4", abs(ref - full) * 4))
        names = [l["name"] + ".Combined" for l in g["layers"] if l["enabled"]]
        if all(n in cycles and n in out and cycles[n].shape == out[n].shape for n in names) and names:
            diagnostics.update({n: rgb_distribution(out[n], cycles[n]) for n in names})

            def column(images):
                return np.concatenate([images[n] for n in names], axis=0)

            neo, base = column(out), column(cycles)
            sheet(
                folder / "layers.png",
                [
                    ("Neo Metal", neo),
                    ("Blender Cycles", base),
                    ("RGB error x4", abs(neo - base) * 4),
                    ("Alpha error x4", np.repeat(abs(neo[..., 3:] - base[..., 3:]) * 4, 3, axis=-1)),
                ],
            )
    sheet(folder / "compare.png", items)
    with (folder / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            [
                "pass_name",
                "status",
                "n",
                "mean",
                "reference_mean",
                "mae",
                "rmse",
                "nrmse",
                "maximum",
                "mismatch",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    (folder / "visited.json").write_text(json.dumps(seen, indent=2))
    (folder / "rgb-errors.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False))
    print(rows[0], flush=True)
    return rows


if __name__ == "__main__":
    import sys

    score(Path(sys.argv[1]), *sys.argv[2:])

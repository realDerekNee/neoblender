"""Visual diagnostics from already-scored EXR pairs. No rendering or writes to the inputs."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from film import read_exr


def visualize(name, neo, cycles):
    if neo.shape != cycles.shape:
        raise ValueError("channel dimensions differ")
    pair = np.stack([neo, cycles])
    if name.endswith("Normal"):
        return np.where((pair != 0).any(axis=-1, keepdims=True), pair * 0.5 + 0.5, 0), "XYZ"
    if name.endswith("Depth"):
        valid = pair < 1e9
        if valid.any():
            lo, hi = pair[valid].min(), pair[valid].max()
            pair = np.where(valid, 1 - 0.85 * (pair - lo) / max(hi - lo, 1e-6), 0)
        else:
            pair = np.zeros_like(pair)
        return pair.repeat(3, -1), "near = white"
    if name.startswith("Crypto"):
        # ID comparisons are bitwise. Hash-derived false color, scaled by coverage.
        ids = pair[..., :1].view(np.uint32)
        colors = ((ids >> np.array([0, 8, 16], np.uint32)) & 255).astype(float) / 255
        return colors * pair[..., 1:2], "ID / weight"
    if name == "Vector":
        limit = max(1.0, float(np.abs(pair).max()))
        return (
            np.stack([np.abs(pair[..., 0]), np.abs(pair[..., 1]), np.linalg.norm(pair[..., 2:], axis=-1)], -1)
            / limit,
            f"{limit:.2g} px",
        )
    if pair.shape[-1] == 1:
        pair = pair.repeat(3, -1)
    rgb = pair[..., :3].clip(0)
    # A single shared display scale preserves differences in brightness.
    scale = float(np.percentile(rgb, 99.5))
    if scale < 1e-5:
        scale = float(rgb.max()) or 1
    x = rgb / scale
    return np.where(x < 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055), f"white {scale:.3g}"


def panel(root, target):
    parts = [
        ("two-layer", "Hero", [
            "Combined", "Diffuse Color", "Diffuse Direct", "Diffuse Indirect", "Glossy Color",
            "Glossy Direct", "Glossy Indirect", "Transmission Color", "Transmission Direct",
            "Transmission Indirect", "Emission", "Environment", "Depth", "Normal", "Vector",
            "CryptoObject00", "CryptoMaterial00", "Denoising Normal", "Denoising Albedo",
            "Denoising Roughness", "Denoising Depth",
        ]),
        ("volume", "Fog", ["Volume Direct", "Volume Indirect"]),
        ("effects", "Hero", ["Shadow Catcher"]),
    ]
    pairs = []
    for case, layer, names in parts:
        d = root / case
        neo, cycles = read_exr(d / "neo.exr"), read_exr(d / "cycles.exr")
        for name in names:
            key = f"{layer}.{name}"
            values, label = visualize(name, neo[key], cycles[key])
            pairs.append((name, values, label))
    rows = (len(pairs) + 1) // 2
    w, h, gap = 192, 108, 6
    cell = 3 * (w + gap) + 22
    stride = h + 40
    size = (2 * cell + 30, 100 + rows * stride + 24)
    canvas = Image.new("RGB", size, (20, 23, 29))
    draw = ImageDraw.Draw(canvas)
    main, label, small = (ImageFont.load_default(size=s) for s in (23, 16, 14))
    white, gray, mint = "#f6f7f7", "#b4bbc5", "#80dcc2"
    draw.text((23, 14), "NeoBlender    /    View Layer passes", fill=white, font=main)
    draw.text((24, 46), "R1   /   Hero 64 spp     +     Volume 128 spp     +     Shadow catcher 32 spp", fill=gray, font=small)
    for col in (0, 1):
        x = 24 + col * cell
        for j, text in enumerate(("Neo Metal", "Blender Cycles", "Display difference x4")):
            draw.text((x + j * (w + gap), 78), text, font=small, fill=mint)
    for i, (name, pair, note) in enumerate(pairs):
        col, line = divmod(i, rows)
        x, y = 24 + col * cell, 100 + line * stride
        draw.line((x, y, x + 3 * w + 2 * gap, y), fill="#39404a")
        draw.text((x, y + 7), name, font=label, fill=white)
        draw.text((x + 3 * w + 2 * gap, y + 9), note, font=small, fill=gray, anchor="rt")
        for j, v in enumerate((pair[0], pair[1], abs(pair[0] - pair[1]) * 4)):
            image = Image.fromarray(np.rint(v.clip(0, 1) * 255).astype("uint8"))
            canvas.paste(image.resize((w, h), Image.Resampling.NEAREST), (x + j * (w + gap), y + 30))
    canvas.save(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing the three fixture EXR pairs")
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    panel(args.root, args.target)

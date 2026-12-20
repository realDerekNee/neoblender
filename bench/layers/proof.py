"""Make shared-transform comparison sheets from the linear score inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from film import read_exr
from quality import FG, BG, FOG, FINAL, pair


def view(config):
    import PyOpenColorIO as ocio
    cfg = ocio.Config.CreateFromFile(str(config))
    cpu = cfg.getProcessor(cfg.getRoleColorSpace("scene_linear"), "sRGB", "Filmic",
                           ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()

    def display(a, gain=1.):
        v = np.ascontiguousarray(a[..., :3] * gain, dtype=np.float32)
        cpu.applyRGB(v)
        return Image.fromarray(np.rint(255 * v.clip(0, 1)).astype("uint8"))
    return display


def font(n):
    for face in ("Arial.ttf", "DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(face, n)
        except OSError:
            pass
    return ImageFont.load_default()


def layout(path, images, labels, row_labels, gap=10):
    w, h = images[0][0].size
    width = len(labels)*(w+gap)+gap
    panel = Image.new("RGB", (width, 42+len(images)*(h+39)+gap), (20, 24, 29))
    draw = ImageDraw.Draw(panel)
    for j, label in enumerate(labels):
        draw.text((gap+j*(w+gap), 11), label, fill=(244, 247, 249), font=font(18))
    for i, (line, label) in enumerate(zip(images, row_labels, strict=True)):
        y = 42+i*(h+39)
        draw.text((gap, y+3), label, fill=(153, 192, 207), font=font(16))
        for j, img in enumerate(line):
            if img.size != (w, h):
                raise ValueError("unequal crop dimensions")
            panel.paste(img, (gap+j*(w+gap), y+30))
    panel.save(path)


def load(d, neo=False):
    images = read_exr(d / ("neo.exr" if neo else "cycles.exr"))
    if not neo:
        images[FINAL] = read_exr(d/"blender.exr")[""]
    return images


def sheets(out, config, high, low=None, trials=None):
    out.mkdir(parents=True, exist_ok=True)
    display = view(config)
    high_spp = json.loads((high[0]/"reference.json").read_text())["samples"]
    high = list(map(load, high))
    truth = {k: pair(high[0][k], high[1][k]) for k in (FINAL, FG, BG, *FOG)}
    def image_diff(x, y):
        diff = abs(np.asarray(x, dtype=np.int16) - np.asarray(y, dtype=np.int16))
        return Image.fromarray(np.uint8(np.minimum(255, diff*4)))
    ha, hb = [display(t[FINAL]) for t in high]
    layout(out/"reference.png", [[ha, hb], [display(truth[FINAL]), image_diff(ha, hb)]],
           ["Cycles   /   reference A", "Cycles   /   reference B"],
           [f"{high_spp} spp each    ·    scene-linear to Filmic, 0 EV", "Left    linear average     /     Right    absolute Filmic difference ×4"])
    if not trials:
        return
    for i, (l, t) in enumerate(zip(low, trials, strict=True)):
        seed = ["a","b"][i]
        data = json.loads((l/"reference.json").read_text())
        low_spp, seed_id = data["samples"], data["seed"]
        cy, neo = load(l), load(t, True)
        ref_img, cy_img, neo_img = (display(img[FINAL]) for img in (truth, cy, neo))
        layout(out/f"final-{seed}.png", [[ref_img, neo_img], [cy_img, image_diff(neo_img, ref_img)]],
               ["Cycles    /    reference & timed baseline", "Neo    /    timed result & residual"],
               [f"Left    Cycles 2 × {high_spp} spp     /     Right    Neo {low_spp} spp    ·    seed {seed_id}",
                f"Left    Cycles {low_spp} spp     /     Right    Neo vs reference, absolute Filmic difference ×4"])
        if i:
            continue
        labels = [f"Cycles   2 × {high_spp}", f"Cycles   {low_spp}", f"Neo   {low_spp}"]
        zoom = truth[FG].shape[1]/960
        regions = [(FG, (250, 108, 530, 348), "Face"), (FG, (70, 22, 350, 262), "Hair"),
                   (BG, (383, 225, 663, 465), "Foliage   +3 EV")]
        lines = [[display(src[k], 8. if k == BG else 1).crop(tuple(round(x*zoom) for x in rect)).resize((560,480),Image.Resampling.NEAREST)
                  for src in (truth, cy, neo)] for k, rect, _ in regions]
        layout(out/"detail.png", lines, labels, [r[2]+f"    /    {2/zoom:g}×, unflipped source layer" for r in regions])
        lines = []
        names = []
        for k, gain in zip([BG, *FOG], [8., 8., 32.], strict=True):
            lines.append([display(src[k], gain) for src in (truth, cy, neo)])
            names.append(k + f"    /    common gain ×{gain:g}")
        layout(out/"layers.png", lines, labels, names)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("--high", nargs=2, type=Path, required=True)
    p.add_argument("--low", nargs=2, type=Path)
    p.add_argument("--neo", nargs=2, type=Path)
    a = p.parse_args()
    sheets(a.out, a.config, a.high, a.low, a.neo)

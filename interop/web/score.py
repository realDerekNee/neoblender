"""PSNR and SSIM of web captures against Blender references (8-bit display images, same size).

    blender -b --python interop/web/score.py -- refs/cycles.png web.png [more.png ...]

Prints one JSON line per image: psnr (dB, RGB), ssim (luma, 7x7 box windows), mean luma ratio.
Run inside Blender for its NumPy and image loader; nothing else is needed.
"""
import bpy, json, sys

import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]


def load(path):
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    a = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    # Blender linearises sRGB PNGs on load: back to the 8-bit display values the eye compared.
    a = a.reshape(h, w, 4)[..., :3]
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(np.clip(a, 0, None), 1 / 2.4) - 0.055)


def box(x, k=7):
    c = np.cumsum(np.cumsum(np.pad(x, ((1, 0), (1, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def ssim(a, b):
    ya, yb = a @ [0.2126, 0.7152, 0.0722], b @ [0.2126, 0.7152, 0.0722]
    ma, mb = box(ya), box(yb)
    va, vb, cv = box(ya * ya) - ma * ma, box(yb * yb) - mb * mb, box(ya * yb) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(np.mean((2 * ma * mb + c1) * (2 * cv + c2) / ((ma * ma + mb * mb + c1) * (va + vb + c2))))


ref = load(argv[0])
for path in argv[1:]:
    x = load(path)
    if x.shape != ref.shape:
        print(json.dumps({"image": path, "error": f"size {x.shape[:2]} != {ref.shape[:2]}"}))
        continue
    mse = float(np.mean((x - ref) ** 2))
    psnr = 10 * np.log10(1 / max(mse, 1e-12))
    luma = lambda i: float(np.mean(i @ [0.2126, 0.7152, 0.0722]))  # noqa: E731
    print(json.dumps({"image": path, "reference": argv[0], "psnr": round(psnr, 2), "ssim": round(ssim(x, ref), 4),
                      "luma_ratio": round(luma(x) / max(luma(ref), 1e-6), 3)}))

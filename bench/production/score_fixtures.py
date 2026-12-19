"""Score only the local P4/P5 controls and regressions, not the entire physics matrix.

Analytic area integral and mirror bounds adapted from bench/physics/score.py at 23e3a59.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from compare_controls import PROFILES, spikes
from compare_probes import buffers


def mirror_mean(case, tiny):
    y, x = np.mgrid[: case["h"], : case["w"]]
    step = case["camera"]["position"][2] * 36 / case["camera"]["lens_mm"] / case["w"]
    x = 1 + (x + 0.5 - case["w"] / 2) * step
    y = (case["h"] / 2 - y - 0.5) * step
    radius = 0.02 if tiny else 0.4
    a = -1 - radius
    b = -np.clip(1.1 * x / 0.9, 1 - radius, 1 + radius)

    def primitive(dx, dy):
        u, v = np.hypot(2, dx), np.hypot(2, dy)
        return (dx / u * np.arctan(dy / u) + dy / v * np.arctan(dx / v)) / (2 * np.pi)

    def strip(x0):
        return primitive(x0 - x, radius - y) - primitive(x0 - x, -radius - y)

    return (400 if tiny else 1) * 0.8 * np.mean(strip(b) - strip(a))


def first_transmission_mean(case):
    """Audit port2. Integrate the unreflected traversal of the slab.

    Solve for the incoming tangent by Snell's law. This is a lower
    bound since paths with internal reflection also reach the target.
    """
    y, x = np.mgrid[: case["h"], : case["w"]]
    step = case["camera"]["position"][2] * 36 / case["camera"]["lens_mm"] / case["w"]
    x = (x + 0.5 - case["w"] / 2) * step
    y = (case["h"] / 2 - y - 0.5) * step
    q, w = np.polynomial.legendre.leggauss(24)
    total = 0.0
    for a, i in zip(0.8 * q, 0.8 * w, strict=True):
        for b, j in zip(0.8 * q, 0.8 * w, strict=True):
            r = np.hypot(x - a, y - b)
            t = r / 2
            for _ in range(5):
                g = np.sqrt(2.25 + 1.25 * t * t)
                jacobian = 1.8 + 0.2 * 2.25 / g**3
                t -= (1.8 * t + 0.2 * t / g - r) / jacobian
            fresnel = 0.5 * (((1 - g) / (1 + g)) ** 2 + ((2.25 - g) / (2.25 + g)) ** 2)
            total += i * j * (1 - fresnel) ** 2 * t / (r * jacobian * (1 + t * t) ** 2)
    return np.mean(total) * 0.02 / np.pi


def edge(rgb):
    mean = rgb.mean((0, 2))
    lo, hi = np.interp([0.1, 0.9], mean, np.arange(len(mean)))
    return hi - lo


def measure(folder):
    cases = json.loads((folder / "inputs.json").read_text())["cases"]
    seeds = sorted({case["seed"] for case in cases.values()})

    def load(k):
        im = buffers(folder / (k + ".aov"))[0]
        if im.shape[:2] != (cases[k]["h"], cases[k]["w"]):
            raise ValueError(k)
        return im.astype(float)

    port2 = first_transmission_mean(cases[f"port2_{seeds[0]}"])
    for seed in seeds:
        suffix = f"_{seed}"
        images = {k.removesuffix(suffix): load(k) for k, v in cases.items() if v["seed"] == seed}
        case = cases["bounce" + suffix]
        fog = images["clearChannel"].mean((0, 1))

        def bias(actual, ref):
            return 100 * (np.mean(actual) / ref - 1)

        yield dict(
            profile=folder.name.removeprefix("prepared-"),
            seed=seed,
            white1_bias_pct=bias(images["clamp1"], 1),
            roughglass_bias_pct=bias(images["roughglass"], 1),
            slab_first_bias_pct=bias(images["port2"], port2),
            white_bias_pct=bias(images["clamp100"], 100),
            mirror_bias_pct=bias(images["bounce"] - images["direct"], mirror_mean(case, False)),
            tiny_mirror_bias_pct=bias(images["tinybounce"] - images["tinydirect"], mirror_mean(case, True)),
            dim_to_bright_bias_pct=bias(images["port60"], 30 * images["port2"].mean()),
            glass=images["matched"].mean(),
            mm=edge(images["millimeters1"]),
            meters=edge(images["meters1"]),
            fog_red=fog[0],
            fog_green=fog[1],
            fog_blue=fog[2],
            isolated=sum(spikes(x) for x in images.values()),
            nonfinite=sum((~np.isfinite(x)).sum() for x in images.values()),
            negative=sum((x < -1.0e-6).sum() for x in images.values()),
        )


def check_native(imgs):
    mm = edge(imgs["millimeters1"])
    if (
        not np.allclose(imgs["matched"], 1, rtol=0, atol=1e-5)
        or not np.allclose(imgs["clearChannel"], [1, 0, 0], rtol=0, atol=1e-5)
        or not 11.8 < mm < 12.8
        or abs(mm - edge(imgs["meters1"])) > 1e-4
    ):
        raise ValueError("native glass, infinity or lens regression")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--before", type=Path)
    args = p.parse_args()
    for mode in ("cpu-native", "metal-native"):
        cur = args.folder / mode
        imgs = {x.stem: buffers(x)[0] for x in cur.glob("*.aov")}
        if len(imgs) != 28 or not all(np.isfinite(x).all() for x in imgs.values()):
            raise ValueError("missing or nonfinite fixture")
        print(
            mode,
            "glass",
            imgs["matched"].mean(),
            "fog",
            imgs["clearChannel"].mean((0, 1)),
            "lens",
            edge(imgs["millimeters1"]),
            edge(imgs["meters1"]),
        )
        check_native(imgs)
        if args.before is not None:
            diff = {
                k for k in imgs if not np.array_equal(buffers(args.before / mode / (k + ".aov"))[0], imgs[k])
            }
            print("changed", sorted(diff))
    rows = [r for profile in PROFILES for r in measure(args.folder / ("prepared-" + profile))]
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for profile in PROFILES:
        data = [r for r in rows if r["profile"] == profile]
        print(
            profile,
            *(
                np.round(np.mean([r[k] for r in data]), 5)
                for k in ("white_bias_pct", "mirror_bias_pct", "tiny_mirror_bias_pct", "isolated")
            ),
        )
    for r in rows:
        if (
            r["nonfinite"]
            or r["negative"]
            or abs(r["glass"] - 1) > 1.0e-5
            or (r["fog_red"], r["fog_green"], r["fog_blue"]) != (1, 0, 0)
            or not 11.8 < r["mm"] < 12.8
            or abs(r["mm"] - r["meters"]) > 1.0e-4
        ):
            raise SystemExit(f"regression {r}")
    physical = [r for r in rows if r["profile"] == "physical"]
    for k in ("white_bias_pct", "mirror_bias_pct"):
        if abs(np.mean([r[k] for r in physical])) > 5:
            raise SystemExit(f"physical setting regression {k}")


if __name__ == "__main__":
    main()

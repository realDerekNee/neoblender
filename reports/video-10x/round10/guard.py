"""Select a whole GOP before encoding it. Never open the baseline movie or held-out stills."""

import sys
import numpy as np
from PIL import Image
from bench import run, exact, stock, digest, pixels, exclusive, transact
from paths import binary, ring

OFFSET = 5


def setup(d, folder, log):
    with exclusive(log["tag"] + "-preflight") as (fd, meter):
        log["binary"] = digest(binary)
        idx = len(list(folder.glob("survey*.log")))
        job, _ = run(
            fd,
            [binary, d, "1920", "1080", "4", "coverage", "0", "240", "/dev/null"],
            folder / f"survey{idx}.log",
        )
        log["survey"] = job
        frames = job.get("result", {}).get("frames", [])
        job["valid"] = [x["frame"] for x in frames] == list(range(240))
    log["locks"].append(meter)


def veto(survey, i):
    if not survey["valid"]:
        return ["no_coverage"]
    result = survey["result"]
    reasons = {s for x in result["frames"][i : i + 20] for s in x["blocked"]}
    if result["motion"]:
        reasons.add("moving_receiver")
    if result["unsupported"]:
        reasons.add("unsupported_material")
    return sorted(reasons)


def luma(a):
    return a[..., 0] * np.float32(0.2126) + a[..., 1] * np.float32(0.7152) + a[..., 2] * np.float32(0.0722)


def rgb(buf):
    return np.frombuffer(pixels(buf), "u1").reshape(1080, 1920, 4)[:, :, :3]


def borders(y):
    for a in (y, y.T):
        for b in (a, a[::-1]):
            yield b[0], b[1:5].mean(0)


def inspect(raw, low):
    """A 24 px moving box detects signed bias and tile errors. Never crop image borders."""
    from scipy.ndimage import uniform_filter

    y = luma(raw)
    small = y.reshape(135, 8, 240, 8).mean(axis=(1, 3))
    diff = small - luma(low)
    patch = uniform_filter(diff, size=3, mode="nearest")
    worst = float(np.max(abs(patch)))
    # The outermost row/column can disappear without moving even one 8x8 mean very much.
    line = max(float(np.mean((outer < 3) & (inside > 13))) for outer, inside in borders(y))
    return dict(patch=worst, line=line, bias=float(np.mean(abs(diff))))


def tiles(x):
    return x.reshape(27, 40, 48, 40).mean(axis=(1, 3))


def measure(raw, judge):
    from scipy.ndimage import gaussian_filter

    def blur(a):
        return gaussian_filter(a, 1.5, radius=5)[5:-5, 5:-5]

    x, y = luma(raw), luma(judge)
    a, b = blur(x), blur(y)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    cross = 2 * (blur(x * y) - a * b) + c2
    var = blur(x * x) - a * a + blur(y * y) - b * b + c2
    err = abs(x - y)
    mse = np.square(raw.astype("f") - judge).mean(dtype="f8")
    return dict(
        psnr=float(10 * np.log10(255**2 / max(mse, 1e-10))),
        ssim=float(np.mean((2 * a * b + c1) * cross / ((a * a + b * b + c1) * var), dtype="f8")),
        mae=float(np.mean(err)),
    ), err


def compare(candidate, native, judge):
    base, x = measure(native, judge)
    new, y = measure(candidate, judge)
    detail = float(np.max(tiles(y - x)))
    edge = max(float(np.mean(e)) for e, _ in borders(y - x))
    reasons = []
    if (
        new["psnr"] < base["psnr"] - 0.20
        or new["ssim"] < base["ssim"] - 0.0015
        or new["mae"] > base["mae"] * 1.10 + 0.04
    ):
        reasons.append("sentinel_error")
    if detail > 3.0 or edge > 1.5:
        reasons.append("local_error")
    return reasons, dict(native=base, paths=new, max_tile_excess=detail, max_edge_excess=edge)


def guard(fd, d, folder, i, row, log):
    reasons = row["veto"] = veto(log["survey"], i)
    # Stop speculating after two failed image audits. Geometric vetoes
    # do not count, nor do checked groups resumed from another scene.
    audited = [g for g in log["groups"] if "probe" in g]
    if not reasons and len(audited) >= 2 and all(g["route"] == "stock" for g in audited[-2:]):
        reasons.append("circuit_breaker")
    if not reasons:
        # An independent, inexpensive image of every frame. Fail closed on an incomplete pass.
        probe = folder / "small.rgba"
        job, _ = run(fd, [stock, d, "240", "135", "8", "raw64", str(i), "20", probe], folder / "small.log")
        row["probe"] = job
        if (
            job["code"]
            or job["result"]["frames"] != 20
            or not probe.exists()
            or probe.stat().st_size != 20 * 240 * 135 * 4
        ):
            reasons.append("probe_failed")
    if not reasons:
        job, frames = ring(fd, d, folder, i)
        row["ring"] = job
        if not job["valid"]:
            reasons.append("path_failed")
    if not reasons:
        low = np.fromfile(probe, "u1").reshape(20, 135, 240, 4)
        checks = [inspect(rgb(v), a) for v, a in zip(frames, low, strict=True)]
        row["check"] = checks
        if max(x["line"] for x in checks) > 0.03:
            reasons.append("border_loss")
        if any(x["patch"] > 32 or x["bias"] > 5 for x in checks):
            reasons.append("tile_bias")
        fingerprints = [digest_pixels(v) for v in frames]
        if len(set(fingerprints)) != 20 or (
            i and fingerprints[0] == log["groups"][-1]["encoded"]["frames"][-1]["sha"]
        ):
            reasons.append("repeated_path_frame")
    if not reasons:
        n = i + OFFSET
        witness = exact(fd, d, folder, n, 1, row["stock"], "sentinel")
        target = folder / "challenge"
        job, _ = run(
            fd, [stock, d, "1920", "1080", "128", "ref", str(n), "1", target], folder / "challenge.log"
        )
        row["challenge"] = job
        if job["code"] or not (target / f"{n:03}.png").exists():
            reasons.append("challenge_failed")
        else:
            with Image.open(target / f"{n:03}.png") as im:
                reject, row["sentinel"] = compare(
                    rgb(frames[OFFSET]), rgb(witness[0]), np.asarray(im.convert("RGB"))
                )
            reasons.extend(reject)
    if reasons:
        row["route"] = "stock"
        # Restart the full group, including OFFSET. Native video denoising
        # has history. A single challenge frame cannot replace a video frame.
        return exact(fd, d, folder, i, 20, row["stock"])
    row["route"] = "paths"
    return frames


def digest_pixels(v):
    from hashlib import sha256

    return sha256(pixels(v)).hexdigest()


if __name__ == "__main__":
    for key in sys.argv[1:]:
        transact(key, key, guard, setup)

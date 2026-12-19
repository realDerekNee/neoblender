"""Score decoded delivery files; independent samples and full-film diagnostics stay separate."""

import csv
import hashlib
import subprocess as sp
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion

from base import old, tmp, out
from series import pairs, holdout
from score import luma, ssim, mean, psnr, tiles, contact

previous = {"monster": "pool", "classroom": "desks"}


def folder(scene):
    return tmp if scene == "duo" else old


def reference(scene, i):
    return np.asarray(Image.open(folder(scene) / f"{scene}-ref256/{i:03}.png").convert("RGB"))


def movie(scene, name):
    if name == "base":
        return folder(scene) / f"{scene}-fine64.mp4"
    if name == "old":
        return old / f"{scene}-{previous[scene]}.mp4"
    return tmp / name / "movie.mp4"


def film(path, ids=None):
    args = ["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-i", path]
    if ids is not None:
        args.extend(["-vf", "select=" + "+".join("eq(n\\,%d)" % i for i in ids), "-fps_mode", "passthrough"])
    with sp.Popen([*args, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=sp.PIPE) as proc:
        for _ in range(240 if ids is None else len(ids)):
            data = proc.stdout.read(1920 * 1080 * 3)
            assert len(data) == 1920 * 1080 * 3
            yield np.frombuffer(data, "uint8").reshape(1080, 1920, 3)
        assert not proc.stdout.read(1) and proc.wait() == 0


def csvout(file, rows):
    with file.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# Review rectangles follow the hand, eye and back between F104 and F147.
def boxes(i):
    a = (i - 104) / 43

    def pos(x, y, dx, dy):
        return round(x + a * dx), round(y + a * dy)

    return {
        "eye": (*pos(659, 688, -5, -71), 138, 110),
        "hand": (*pos(509, 614, -1, -66), 134, 116),
        "back": (*pos(771, 602, -5, -65), 125, 105),
    }


def rims(i, ref, res):
    for region, (x, y, w, h) in boxes(i).items():
        a = ref[y : y + h, x : x + w].astype("f")
        # Brown wall versus gray / violet subject. Do not use test outputs
        # to locate the silhouette. Reject the perimeter of the crop.
        mask = (a[:, :, 2] - a[:, :, 1]) > -8
        band = binary_dilation(mask, iterations=3) ^ binary_erosion(mask, iterations=3)
        band[:3] = False
        band[-3:] = False
        band[:, :3] = False
        band[:, -3:] = False
        e = res[y : y + h, x : x + w][band]
        assert len(e)
        yield dict(
            region=region,
            x=x,
            y=y,
            w=w,
            h=h,
            pixels=len(e),
            mae=mean(abs(e)),
            dark=mean(np.maximum(-e, 0)),
            bright=mean(np.maximum(e, 0)),
            p95=float(np.percentile(abs(e), 95)),
            above8=mean(abs(e) > 8),
        )


def frameset(scene):
    return pairs + ([] if scene == "classroom" else holdout)


def evaluate(scene, keys):
    methods = ["base"] + (["old"] if scene in previous else []) + keys
    starts = frameset(scene)
    ids = {i + j for i in starts for j in range(2)}
    result = []
    temporal = []
    edge = []
    local = []
    prev = {}
    unique = {k: set() for k in methods}
    for i, images in enumerate(zip(*(film(movie(scene, k)) for k in methods), strict=True)):
        if i in ids:
            ref = reference(scene, i)
            yy = luma(ref.astype("f"))
        for k, img in zip(methods, images):
            unique[k].add(hashlib.sha256(img).digest())
            rgb = img.astype("f")
            y = luma(rgb)
            if k == "base":
                base = y
            gap = y - base
            temporal.append(
                dict(
                    scene=scene,
                    method=k,
                    frame=i,
                    mean_y=mean(y),
                    change=None if not i else mean(abs(y - prev[k, "y"])),
                    gap=mean(abs(gap)),
                    delta_gap=None if not i else mean(abs(gap - prev[k, "gap"])),
                )
            )
            prev[k, "y"] = y
            prev[k, "gap"] = gap
            if i not in ids:
                continue
            e = y - yy
            dt = e - prev[k, "e"] if i - 1 in starts else None
            prev[k, "e"] = e
            bins = tiles(e)
            if k == "base":
                stock = bins
            delta = bins - stock
            v, u = np.unravel_index(delta.argmax(), delta.shape)
            local.append(
                dict(scene=scene, method=k, frame=i, x=u * 40, y=v * 40, max_tile_increase=delta[v, u])
            )
            row = dict(
                scene=scene,
                method=k,
                group="main" if i in pairs or i - 1 in pairs else "extra",
                frame=i,
                psnr=psnr(rgb - ref),
                ssim=ssim(y, yy),
                mae=mean(abs(e)),
                tmae=None if dt is None else mean(abs(dt)),
            )
            if scene == "monster" and i in [104, 147]:
                for r in rims(i, ref, e):
                    edge.append(dict(frame=i, method=k, **r))
            if scene == "duo":
                x, b = contact(i)
                row.update(
                    mirror=mean(abs(e[345:502, 704:1216])),
                    stage=mean(abs(e[558:825, 280:1664])),
                    floor=mean(abs(e[825:, 240:1680])),
                    red=mean(abs(e[b - 190 : b, x - 98 : x + 98])),
                )
            if scene == "classroom":
                row.update(
                    front_rows=mean(abs(e[615:])),
                    desk=mean(abs(e[810:, 1260:])),
                    blinds=mean(abs(e[310:620, 400:698])),
                )
            result.append(row)
    assert all(len(v) == 240 for v in unique.values())
    stats = []
    for group in ["main"] if scene == "classroom" else ["main", "extra"]:
        for k in methods:
            data = [d for d in result if d["method"] == k and d["group"] == group]
            assert len(data) == (12 if group == "main" else 8)
            m = {field: mean([r[field] for r in data if r[field] is not None]) for field in list(data[0])[4:]}
            if k == "base":
                original = m
            metrics = (
                m["psnr"] >= max(38.51 if scene == "classroom" else 0, original["psnr"] - 0.30)
                and m["ssim"] >= original["ssim"] - 0.003
                and m["tmae"] <= 1.1 * original["tmae"]
            )
            stats.append(
                dict(
                    scene=scene,
                    method=k,
                    group=group,
                    **m,
                    psnr_delta=m["psnr"] - original["psnr"],
                    temporal_ratio=m["tmae"] / original["tmae"],
                    meets=metrics,
                )
            )
            print(scene, k, group, [round(v, 5) for v in m.values()], metrics, flush=True)
    for kind, rows in [
        ("quality", stats),
        ("frames", result),
        ("sequence", temporal),
        ("tiles", local),
        ("rims", edge),
    ]:
        if rows:
            csvout(out / f"{scene}-{kind}.csv", rows)


def fast(scene, keys):
    starts = frameset(scene)
    ids = sorted(i + j for i in starts for j in (0, 1))
    for k in keys:
        p = movie(scene, k)
        if not p.exists():
            continue
        scores = []
        times = []
        prev = None
        for i, img in zip(ids, film(p, ids), strict=True):
            d = img.astype("f") - reference(scene, i)
            scores.append(psnr(d))
            e = luma(d)
            if i - 1 in starts:
                times.append(mean(abs(e - prev)))
            prev = e
        by_id = dict(zip(ids, scores, strict=True))
        scores = [by_id[i + j] for i in starts for j in (0, 1)]
        times_by_id = dict(zip(sorted(starts), times, strict=True))
        times = [times_by_id[i] for i in starts]
        print(
            k,
            "PSNR",
            np.round(scores, 3),
            "average",
            mean(scores[:12]),
            "extra",
            mean(scores[12:]) if len(ids) > 12 else "-",
            "tmae",
            mean(times[:6]),
            flush=True,
        )


if __name__ == "__main__":
    (fast if sys.argv[1] == "fast" else evaluate)(sys.argv[2], sys.argv[3:])

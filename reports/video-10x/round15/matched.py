"""R15 same-version, same-frame diagnostics when the two deliveries have unequal lengths.

This code has no renderer. Read only previously returned, sealed 20-frame groups.
The resulting window never gets an overall pass, throughput ratio or extrapolation.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess as sp

import numpy as np
from PIL import Image, ImageDraw
from offline15 import docs, work, detail, g, q, references, boxes
from stages14 import rgb
import review15 as view
import closeout

root = docs / "paired"


def sources(scene, count, verify):
    assert scene in ("cloister", "cone") and 20 <= count <= 240 and count % 20 == 0
    rows = []
    for tag in (scene + "-64", scene):
        checkpoint = root / "checkpoint" / f"{tag}.json"
        if verify and checkpoint.is_file():
            # Use the sealed checkpoint even if another lease finished later.
            saved = closeout.partial
            try:
                closeout.partial = checkpoint.parent
                item = json.loads(checkpoint.read_text())
                assert closeout.report(tag, item, False, "verify")["frames"] >= count
            finally:
                closeout.partial = saved
            if (docs / f"{tag}.json").is_file():
                full = json.loads((docs / f"{tag}.json").read_text())
                assert item["groups"] == full["groups"][:len(item["groups"])]
        else:
            mode = "verify" if verify else "live"
            item, full = closeout.receipt(tag, mode)
            assert item and closeout.report(tag, item, full, mode)["frames"] >= count
        for j in range(count // 20):
            first = j * 20
            group = item["groups"][j]
            loc = Path(tag) / f"{first:03}" / "group.mp4"
            target = root / loc
            if not verify and not target.exists():
                assert q.sha(work / loc) == group["sha"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(work / loc, target)
            assert group["sha"] == q.sha(target)
            rows.append(dict(stream=tag, first=first, sha256=group["sha"]))
        for k, i in boxes:
            if k != scene or i >= count:
                continue
            loc = Path(tag) / f"{i:03}.png"
            if not verify and not (root / loc).exists():
                shutil.copyfile(work / loc, root / loc)
            yield tag, i, rgb((root / loc).read_bytes(), item["groups"][i // 20]["frames"][i % 20]["sha"])
    g.store(f"paired/{scene}-sources.csv", rows, verify)


def read_frames(path, n, width=1920, height=1080):
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "2",
        "-i",
        path,
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    with sp.Popen(cmd, stdout=sp.PIPE) as child:
        for _ in range(n):
            yield np.frombuffer(child.stdout.read(width * height * 3), "u1").reshape(height, width, 3)
        assert not child.stdout.read(1)
    assert child.returncode == 0


def pairs(k, n):
    for start in range(0, n, 20):
        sources = [read_frames(root / tag / f"{start:03}" / "group.mp4", 20) for tag in (k + "-64", k)]
        yield from zip(*sources, strict=True)


def stats(k, n, raw, verify):
    refs = references(k, True)
    rows, local = [], []
    last = None
    worst = slowest = None
    temporal = []
    pictures = {}

    def extract(picked, i, ref, a, b, change, diff=None):
        def square(im):
            return ((im.astype("f") - ref) ** 2).sum(axis=2)

        err = square(b) - square(a) if diff is None else diff
        score = f"{change:+.3f} dB" if diff is None else f"{change:.3f}x"
        if not verify:
            view.p = root
            view.explain["space"] = "已配对帧中 PSNR 相对原版最低"
            view.explain["time"] = "已配对帧中时间残差比最高"
            shot = view.screenshot(k, picked, i, score, ref, a, b, err)
        else:
            shot = next(
                x
                for x in json.loads((root / f"{k}-review.json").read_text())["stills"]
                if x["reason"] == picked
            )
        assert shot["frame"] == i and shot["score"] == score and q.sha(root / shot["file"]) == shot["sha"]
        x, y, x1, y1 = shot["crop"]
        expected = boxes.get((k, i), {}).get(picked, view.box(view.maximum(err), 304, 177))
        assert tuple(shot["crop"]) == tuple(expected)
        sheet = np.asarray(Image.open(root / shot["file"]).convert("RGB"))
        for offset, src in zip(view.X, (ref, a, b), strict=True):
            roi = np.repeat(np.repeat(src[y:y1, x:x1], 2, axis=0), 2, axis=1)
            assert np.array_equal(roi, sheet[504:858, offset : offset + 608])
        return shot

    for i, (a, b) in enumerate(pairs(k, n)):
        if i not in refs:
            continue
        ref = refs[i]
        y = view.luma(ref)
        errors = []
        for tag, arm, frame in ((k + "-64", "base", a), (k, "new", b)):
            v = g.assess6.metrics(frame, ref, k)[0]
            err = view.luma(frame) - y
            tmae = g.avg(abs(err - last[len(errors)])) if i - 1 in refs else ""
            errors.append(err)
            rows.append(
                dict(
                    frame=i,
                    arm=arm,
                    cohort=g.labels[i],
                    psnr=v["psnr"],
                    ssim=v["ssim"],
                    center=g.avg(abs(err[g.box])),
                    tmae=tmae,
                    sha256=sha256(frame.tobytes()).hexdigest(),
                )
            )
            if (k, i) in boxes:
                for stage, img in (("decoded", frame), ("source", raw[tag, i])):
                    for d in detail(k, i, ref, img):
                        local.append(dict(frame=i, arm=arm, stage=stage, **d))
        if i - 1 in refs:
            step = [abs(e - prev) for e, prev in zip(errors, last, strict=True)]
            ratio = rows[-1]["tmae"] / rows[-2]["tmae"]
            if slowest is None or ratio > slowest[-2]:
                slowest = (i, ref, a, b, ratio, step[1] - step[0])
            prev_y = view.luma(refs[i - 1])
            edge = np.maximum(np.hypot(*np.gradient(prev_y)), np.hypot(*np.gradient(y))) > 12
            regions = {"full": np.s_[:, :], "edge": edge, "other": ~edge}
            for j in (i - 1, i):
                for name, (x, y0, x1, y1) in boxes.get((k, j), {}).items():
                    regions[name] = np.s_[y0:y1, x:x1]
            for name, mask in regions.items():
                base, new = [g.avg(e[mask]) for e in step]
                temporal.append(dict(
                    first=i - 1, second=i, region=name, pixels=step[0][mask].size,
                    base=base, new=new, ratio=new / base,
                ))
        last = errors
        change = rows[-1]["psnr"] - rows[-2]["psnr"]
        if worst is None or change < worst[-1]:
            worst = (i, ref, a, b, change)
        for region in boxes.get((k, i), {}):
            pictures[region] = extract(region, i, ref, a, b, change)
    assert i + 1 == n and [v["frame"] for v in rows[::2]] == [i for i in g.ids if i < n]
    pictures["space"] = extract("space", *worst)
    pictures["time"] = extract("time", *slowest)
    g.store(f"paired/{k}-temporal.csv", temporal, verify)
    g.store(f"paired/{k}-frames.csv", rows, verify)
    if local:
        g.store(f"paired/{k}-detail.csv", local, verify)
    print(
        k,
        n,
        "decoded pairs",
        len(rows) // 2,
        "PSNR minimum delta",
        worst[0],
        worst[-1],
        "details",
        local,
        flush=True,
    )
    return list(pictures.values())


def make_movie(k, n, crop, path):
    _, title, _, credit = view.scenes[k]
    base = Image.new("RGB", (1920, 1080), view.ink)
    d = ImageDraw.Draw(base)
    view.label(d, (24, 38), "NEOBLENDER    /    R15", 25, view.teal, mono=True, bold=True)
    view.label(d, (441, 38), title, 29, view.white, bold=True)
    view.label(d, (754, 38), f"仅比较前 {n} 帧    /    整片未验收", 23, view.gold, bold=True)
    view.label(d, (1470, 38), "四倍慢放", 23, view.muted, right=True)
    d.line((24, 71, 1896, 71), "#344955", 3)
    for x, name, color in (
        (24, "原版    /    64 spp", view.gold),
        (968, "Q    /    自适应采样与视频降噪", view.white),
    ):
        view.label(d, (x, 102), name, 25, color, bold=True)
        focus = "柱基与石阶" if k == "cloister" and n > 60 else "相同像素区域"
        view.label(d, (x, 683), f"200%    /    {focus}", 22, view.white, bold=True)
        view.label(
            d, (x + 928, 683), f"x {crop[0]:04}    y {crop[1]:04}", 18, view.muted, right=True, mono=True
        )
    view.label(d, (24, 1055), credit, 17, view.muted)
    view.label(d, (1896, 1055), "下排最近邻放大，保留同一时刻的原始像素", 18, view.muted, right=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        "1920x1080",
        "-pix_fmt",
        "rgb24",
        "-framerate",
        "6",
        "-i",
        "-",
        "-an",
        "-vf",
        "fps=24",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-threads",
        "3",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        path,
    ]
    with sp.Popen(cmd, stdin=sp.PIPE) as proc:
        for i, sources in enumerate(pairs(k, n)):
            out = base.copy()
            d = ImageDraw.Draw(out)
            view.label(d, (1896, 38), f"F{i:03} / {n - 1:03}", 24, view.white, mono=True, right=True)
            d.line((24, 71, 24 + round(1872 * i / (n - 1)), 71), view.teal, 3)
            for x, src in zip((24, 968), sources, strict=True):
                im = Image.fromarray(src)
                out.paste(im.resize((928, 522), Image.Resampling.LANCZOS), (x, 133))
                view.mark(d, (x, 133), crop, 928 / 1920)
                out.paste(im.crop(crop).resize((928, 322), Image.Resampling.NEAREST), (x, 710))
            proc.stdin.write(out.tobytes())
    assert proc.returncode == 0 and i == n - 1


def review(k, n, verify):
    raw = {(tag, i): im for tag, i, im in sources(k, n, verify)}
    stills = stats(k, n, raw, verify)
    path = root / f"{k}-slow.mp4"
    crop = view.box(stills[0]["center"], 464, 161)
    if not verify:
        make_movie(k, n, crop, path)
    records = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=best_effort_timestamp_time:stream=width,height,r_frame_rate",
                "-of",
                "json",
                path,
            ]
        )
    )
    assert records["streams"] == [dict(width=1920, height=1080, r_frame_rate="24/1")]
    assert len(records["frames"]) == n * 4 and all(
        abs(float(v["best_effort_timestamp_time"]) - i / 24) < 1.0e-5 for i, v in enumerate(records["frames"])
    )
    checks = []
    movie = read_frames(path, 4 * n)
    x, y, x1, y1 = crop
    for i, v in enumerate(pairs(k, n)):
        source = [view.luma(img[y:y1, x:x1]) for img in v]
        for j in range(4):
            frame = next(movie)
            errors = []
            for at, target in zip((24, 968), source, strict=True):
                crop2 = view.luma(frame[710:1032, at : at + 928]).reshape(161, 2, 464, 2).mean((1, 3))
                errors.append(g.avg(abs(crop2 - target)))
            checks.append(dict(source=i, displayed=i * 4 + j, base=errors[0], new=errors[1]))
    assert next(movie, None) is None and len(checks) == 4 * n
    g.store(f"paired/{k}-check.csv", checks, verify)
    manifest = dict(
        first=0, last=n - 1, count=n, stills=stills, crop=list(crop), movie=path.name, sha256=q.sha(path)
    )
    file = root / f"{k}-review.json"
    if not verify:
        file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    assert json.loads(file.read_text()) == json.loads(json.dumps(manifest))
    print(k, "checked", n * 4, "slow frames, max crop MAE", max(max(r["base"], r["new"]) for r in checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("cone", "cloister"))
    parser.add_argument("frames", type=int)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    review(args.scene, args.frames, args.verify)

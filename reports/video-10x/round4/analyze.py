"""Score only outputs that have finished validation. Reference access is isolated here."""

import json
import hashlib
from statistics import mean as avg
import sys

import numpy as np
from PIL import Image

from capture import tmp, here, frames, budgets, sha
from measure import csvout, film, rims, reference as old_reference
from score import psnr, luma, ssim, tiles, mean
from series import pairs, holdout

prev = here.parent / "round3"
old = here.parent / "production"


def take(path, n):
    return list(film(path, [n]))[0]


def reference(scene, i):
    if scene == "blind":
        folder = json.loads((here / "blind-audit.json").read_text())["ref_folders"].get(str(i))
        src = tmp / "audit-stock" / folder if folder else tmp / "blind-ref256"
        return np.asarray(Image.open(src / f"{i:03}.png").convert("RGB"))
    return old_reference(scene, i)


def movie(scene, kind):
    if kind == "new":
        return tmp / (scene + "-film") / "movie.mp4"
    if kind == "prev":
        return prev / f"sources/{scene}-new.mp4"
    if scene == "blind":
        return tmp / "audit-stock/movie.mp4"
    if scene == "duo":
        return prev / "sources/duo-64.mp4"
    return old / f"sources/{scene}-fine64.mp4"


def attempts(job):
    return [json.loads(line) for line in (job / "attempts.jsonl").read_text().splitlines()]


def test_image(image, ref):
    err = image.astype("f") - ref
    e = luma(err)
    return dict(
        psnr=psnr(err),
        ssim=ssim(luma(image.astype("f")), luma(ref.astype("f"))),
        mae=mean(abs(e)),
        front_mae=mean(abs(e[640:])),
        right_mae=mean(abs(e[:640, 1488:])),
        front_mse=mean(err[640:] ** 2),
        right_mse=mean(err[:640, 1488:] ** 2),
    )


def probes(job):
    records = attempts(job)
    samples = [r for r in records if not r["errors"]]
    assert {r["first"] for r in records} == set(frames) and all(r["n"] == 1 for r in records)
    assert len(samples) == len(budgets) * len(frames)
    assert samples[0]["reused"] == 0 or any(r["errors"] for r in records)
    assert all(r["reused"] == r["anchors"] for r in samples[1:])
    ref = {i: reference("classroom", i) for i in frames}
    data = []
    for k in ["base", "prev", "detail", *budgets]:
        for i in frames:
            if k in budgets:
                (r,) = [r for r in samples if r["probe"] == k and r["first"] == i]
                assert sha(job / r["file"]) == r["sha256"]
                image = take(job / r["file"], 0)
            else:
                path = (prev / "sources/classroom-detail.mp4") if k == "detail" else movie("classroom", k)
                image = take(path, i)
            data.append(dict(method=k, frame=i, **test_image(image, ref[i])))
    csvout(here / "classroom-frames.csv", data)
    results = []
    for k in ["base", "prev", "detail", *budgets]:
        points = [r for r in data if r["method"] == k]
        m = {x: avg(p[x] for p in points) for x in list(data[0])[2:]}
        if k == "base":
            base = m
        work = setup = area = total = ratio = first = last = patch = observed = 0.0
        if k in budgets:
            views = [r for r in samples if r["probe"] == k]
            # Optimistic single-process approximation. All observed cold-start
            # overhead is charged once. Extra spans/encoding can only add cost.
            initial = records.index(samples[0])
            setup = (
                samples[0]["clock"] - samples[0]["frame_work"] + sum(r["clock"] for r in records[:initial])
            )
            work = avg(r["frame_work"] for r in views)
            patch = avg(r["patch_ms"] / 1000 for r in views)
            area = avg(r["patch_pixels"] / (1920 * 1080) for r in views)
            fails = sum(r["clock"] for r in records[initial:] if r["errors"] and r["probe"] == k)
            total = setup + 240 * work + fails
            # Alternative: charge the discarded work just once instead of
            # extrapolating the failure rate of three probes to 240 frames.
            lost = sum(e["lost"] for r in views for e in r["recovered"])
            observed = total - (240 / len(views) - 1) * lost
            first = setup + 240 * min(r["frame_work"] for r in views) + fails
            last = setup + 240 * max(r["frame_work"] for r in views) + fails
            ratio = stock("classroom")[1] / total
        passed = m["front_mae"] <= base["front_mae"] and m["right_mae"] <= base["right_mae"]
        result = dict(
            method=k,
            **m,
            areas_ok=passed,
            charged_setup=setup,
            mean_s=work,
            mean_patch_s=patch,
            area=area,
            estimate_s=total,
            once_s=observed,
            low_s=first,
            high_s=last,
            estimate_ratio=ratio,
        )
        results.append(result)
        print(
            k,
            *[
                round(result[f], 4)
                for f in [
                    "psnr",
                    "front_mae",
                    "right_mae",
                    "area",
                    "mean_s",
                    "estimate_s",
                    "estimate_ratio",
                ]
            ],
            passed,
            flush=True,
        )
    csvout(here / "classroom-gate.csv", results)
    # The trigger uses only the primary automatic configuration.
    auto = next(r for r in results if r["method"] == "auto")
    print("GATE", auto["areas_ok"] and auto["estimate_ratio"] >= 10, flush=True)
    evidence(job, records, [s["file"] for s in samples], "classroom")


def stock(scene):
    import csv

    if scene == "blind":
        good = json.loads((here / "blind-audit.json").read_text())
        assert good["sha256"] == sha(movie(scene, "base"))
        return good["success"], good["wall"]
    with (prev / "stock.csv").open() as f:
        (r,) = [r for r in csv.DictReader(f) if r["scene"] == scene]
    assert sha(movie(scene, "base")) == r["sha256"]
    return float(r["success"]), float(r["wall"])


def evidence(job, records, used, scene):
    rows = []
    surveys = []
    retries = []
    for r in records:
        data = {
            k: r.get(k, "")
            for k in (
                "file",
                "first",
                "n",
                "probe",
                "exit",
                "saved",
                "process",
                "clock",
                "sha256",
                "content",
                "frame_work",
                "anchors",
                "reused",
                "spp_view",
                "retraced",
                "anchor_ms",
                "patch_ms",
                "survey_ms",
                "replay_gpu_ms",
                "patch_pixels",
                "misses",
            )
        }
        data.update(
            kept=r["file"] in used, errors=" ".join(r["errors"])[:360], recoveries=len(r["recovered"])
        )
        rows.append(data)
        for s in r["recovered"]:
            retries.append(dict(file=r["file"], **s))
        for s in r["surveys"]:
            regions = s["regions"]
            rays = sum(w * h * n for x, y, w, h, n in regions)
            surveys.append(
                dict(
                    file=r["file"],
                    frame=s["frame"],
                    risk=s["risk"],
                    gloss=s["gloss"],
                    mixed=s["coverage"],
                    checked=s["checked"],
                    patch_count=len(regions),
                    pixels=sum(w * h for x, y, w, h, n in regions),
                    paths=rays,
                    regions=json.dumps(regions, separators=(",", ":")),
                )
            )
    csvout(here / f"{scene}-attempts.csv", rows)
    csvout(here / f"{scene}-surveys.csv", surveys)
    if retries:
        csvout(here / f"{scene}-recoveries.csv", retries)


def full(scene, job):
    result = json.loads((job / "result.json").read_text())
    path = job / "movie.mp4"
    assert sha(path) == result["sha256"]
    history = attempts(job)
    keep = [r for r in history if r["file"] in result["segments"]]
    assert [
        i for r in sorted(keep, key=lambda r: r["first"]) for i in range(r["first"], r["first"] + r["n"])
    ] == list(range(240))
    evidence(job, history, result["segments"], scene)
    success, total = stock(scene)
    wall = result["wall"]
    result.update(
        stock_success=success,
        stock_total=total,
        ratio=total / wall,
        clean=success / wall,
        failed_blocks=len(history) - len(keep),
        patch_s=sum(r["patch_ms"] for r in keep) * 0.001,
        view_s=sum(r["anchor_ms"] for r in keep) * 0.001,
        survey_s=sum(r["survey_ms"] for r in keep) * 0.001,
        replay_s=sum(r["replay_gpu_ms"] for r in keep) * 0.001,
        coverage=sum(r["patch_pixels"] for r in keep) / (1920 * 1080 * 240),
        recovered=[s for r in history for s in r["recovered"]],
    )
    print(
        scene,
        {k: round(v, 4) for k, v in result.items() if isinstance(v, float)},
        "recoveries",
        len(result["recovered"]),
        flush=True,
    )
    (here / f"{scene}-result.json").write_text(json.dumps(result, indent=2) + "\n")
    ids = {k + t for k in pairs + holdout for t in [0, 1]}
    methods = {"base": movie(scene, "base")}
    if scene != "blind":
        methods["prev"] = movie(scene, "prev")
    methods["new"] = path
    hashes = {k: set() for k in methods}
    seq = []
    quality = []
    prev_y = {}
    overs = []
    rim = []
    tags = []
    for i, arr in enumerate(zip(*(film(v) for v in methods.values()), strict=True)):
        if i in ids:
            ref = reference(scene, i)
            truth = luma(ref.astype("f"))
            tags.append(dict(frame=i, sha256_rgb=hashlib.sha256(ref.tobytes()).hexdigest()))
        for k, img in zip(methods, arr, strict=True):
            hashes[k].add(hashlib.sha256(img).digest())
            rgb = img.astype("f")
            y = luma(rgb)
            if k == "base":
                original = y
            gap = y - original
            seq.append(
                dict(
                    frame=i,
                    method=k,
                    mean_y=mean(y),
                    change=mean(abs(y - prev_y[k])) if i else None,
                    gap=mean(abs(gap)),
                    dt=mean(abs(gap - prev_y[k, "gap"])) if i else None,
                )
            )
            prev_y[k], prev_y[k, "gap"] = y, gap
            if i not in ids:
                continue
            err = y - truth
            pair = i - 1 in pairs + holdout
            row = dict(
                frame=i,
                method=k,
                group="main" if i in pairs or i - 1 in pairs else "extra",
                psnr=psnr(rgb - ref),
                ssim=ssim(y, truth),
                mae=mean(abs(err)),
                tmae=mean(abs(err - prev_y[k, "error"])) if pair else None,
            )
            if scene == "duo":
                row.update(
                    mirror=mean(abs(err[345:502, 704:1216])),
                    stage=mean(abs(err[558:825, 280:1664])),
                    floor=mean(abs(err[825:, 240:1680])),
                )
            if scene == "monster" and i in (104, 147):
                for entry in rims(i, ref, err):
                    rim.append(dict(method=k, frame=i, **entry))
            prev_y[k, "error"] = err
            tile = tiles(err)
            if k == "base":
                baseline = tile
            delta = tile - baseline
            v, u = np.unravel_index(delta.argmax(), delta.shape)
            overs.append(dict(frame=i, method=k, x=u * 40, y=v * 40, above=delta[v, u]))
            quality.append(row)
    assert all(len(v) == 240 for v in hashes.values())
    agg = []
    for group, n in [("main", 12), ("extra", 8)]:
        for k in methods:
            rows = [r for r in quality if r["method"] == k and r["group"] == group]
            assert len(rows) == n
            m = {x: avg(r[x] for r in rows if r[x] is not None) for x in list(rows[0])[3:]}
            if k == "base":
                base = m
            ok = (
                m["psnr"] >= base["psnr"] - 0.3
                and m["ssim"] >= base["ssim"] - 0.003
                and m["tmae"] <= base["tmae"] * 1.1
            )
            print(k, group, *[round(v, 5) for v in m.values()], ok, flush=True)
            agg.append(dict(method=k, group=group, **m, passed=ok))
    for name, rows in [
        ("frames", quality),
        ("quality", agg),
        ("references", tags),
        ("rims", rim),
        ("sequence", seq),
        ("tiles", overs),
    ]:
        if rows:
            csvout(here / f"{scene}-{name}.csv", rows)


if __name__ == "__main__":
    scene = sys.argv[1]
    folder = tmp / (sys.argv[2] if len(sys.argv) > 2 else scene + "-film")
    if scene == "classroom":
        probes(folder)
    else:
        full(scene, folder)

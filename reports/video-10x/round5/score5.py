"""Evaluate only completed exports. Do not give the integrator access to truth or masks."""

import json
from statistics import mean
import sys

import numpy as np
from capture5 import cases, here, tmp, sha

sys.path.insert(0, str(here.parent / "round4"))
from analyze import reference, movie, stock, take, luma, psnr, ssim, csvout
from score import tiles


def load(tag):
    data = [json.loads(line) for line in (here / (tag + ".jsonl")).read_text().splitlines()]
    return data


def read(tag, scene, i):
    if tag == "film64":
        return take(movie(scene, "base"), i), {}
    rows = [r for r in load(tag) if r["scene"] == scene and r["frame"] == i]
    (r,) = [r for r in rows if not r["errors"]]
    path = tmp / tag / r["name"]
    assert sha(path) == r["sha256"]
    img = take(path, 0)
    times = dict(
        cold=sum(row["wall"] for row in rows), failure=sum(row["wall"] for row in rows if row["errors"])
    )
    if r["events"]:
        event = r["events"][0]
        assert event["start"] == i - r["radius"] and len(event["path_seconds"]) == 2 * r["radius"] + 1
        (out,) = event["outputs"]
        assert out["frame"] == i
        v = event["path_seconds"]
        fixed = r["wall"] - sum(v) - out["total"]
        times.update(
            path=mean(v),
            min_path=min(v),
            max_path=max(v),
            resolve=out["resolve"],
            post=out["total"] - out["resolve"],
            fixed=fixed,
            packet_bytes=event["packet_bytes"],
        )
    return img, times


def metrics(img, ref, scene):
    diff = img.astype("f") - ref
    a, b = luma(img.astype("f")), luma(ref.astype("f"))
    y = abs(a - b)
    s = scene == "classroom"
    return dict(
        psnr=psnr(diff),
        ssim=ssim(a, b),
        mae=float(y.mean(dtype="f8")),
        front=float(y[640:].mean(dtype="f8")) if s else None,
        window=float(y[:640, 1488:].mean(dtype="f8")) if s else None,
        metal=float(y[306:614, 836:1764].mean(dtype="f8")) if not s else None,
        hotspot=float(y[440:480, 1280:1320].mean(dtype="f8")) if not s else None,
    ), tiles(y)


def evaluate(tags):
    rows = []
    summary = []
    for scene, ids in cases.items():
        original = stock(scene)[0]
        refs = {f: reference(scene, f) for f in ids}
        baseline = {}
        for tag in ["film64", "base64", "base8", *tags]:
            points = []
            for f in ids:
                img, costs = read(tag, scene, f)
                values, t = metrics(img, refs[f], scene)
                if tag == "film64":
                    baseline[f] = t
                delta = t - baseline[f]
                v, u = np.unravel_index(delta.argmax(), t.shape)
                row = dict(
                    scene=scene,
                    tag=tag,
                    frame=f,
                    **values,
                    worst=float(delta[v, u]),
                    x=u * 40,
                    y=v * 40,
                    **costs,
                )
                rows.append(row)
                points.append(row)
            result = dict(scene=scene, tag=tag, stock=original)
            for key in list(points[0])[3:]:
                if key in ("x", "y"):
                    continue
                result[key] = mean(row[key] for row in points) if points[0][key] is not None else None
            if tag == "film64":
                base = result
            if tag == "base64":
                single = result
            if tag not in ["film64", "base64", "base8"]:
                extra = sum(r["failure"] for r in points)
                common = result["fixed"] + extra + 240 * (result["resolve"] + result["post"])
                seconds = common + 240 * result["path"]
                result.update(
                    seconds=seconds,
                    fast_s=common + 240 * result["min_path"],
                    slow_s=common + 240 * result["max_path"],
                    speed=original / seconds,
                    cold_speed=single["cold"] / result["cold"],
                )

                def passed(b):
                    return (
                        result["psnr"] >= b["psnr"] - 0.30
                        and result["ssim"] >= b["ssim"] - 0.003
                        and all(
                            result[k] <= b[k]
                            for k in (["front", "window"] if scene == "classroom" else ["metal"])
                        )
                    )

                result.update(
                    film_ok=passed(base),
                    single_ok=passed(single),
                    passed=passed(base) and passed(single) and result["speed"] >= 5,
                )
            summary.append(result)
            print(
                scene,
                tag,
                *(
                    round(result[k], 5)
                    for k in [
                        "psnr",
                        "ssim",
                        "mae",
                        "front",
                        "window",
                        "metal",
                        "hotspot",
                        "cold",
                        "seconds",
                        "speed",
                    ]
                    if result.get(k) is not None
                ),
                result.get("passed", ""),
                flush=True,
            )

    def dump(name, rows):
        fields = dict.fromkeys(k for row in rows for k in row)
        csvout(here / name, [dict(fields, **r) for r in rows])

    dump("frames.csv", rows)
    dump("summary.csv", summary)
    print("qualified", [k for k in tags if all(r["passed"] for r in summary if r["tag"] == k)])


if __name__ == "__main__":
    evaluate(sys.argv[1:])

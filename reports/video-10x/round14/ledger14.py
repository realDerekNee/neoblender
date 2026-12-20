"""Cross-check the value of every completed path and the full delivery budget."""

from score14 import g, p, q, read, area, keys, audit
from collections import Counter
from statistics import mean
import sys


def tables(k, verify):
    info = audit(k)
    rows = []
    for job in read(k)["jobs"]:
        if not job["finished"]:
            continue
        stats = job["counters"]
        assert len(stats) == 40
        for i, (guide, im) in enumerate(zip(stats[::2], stats[1::2], strict=True)):
            assert guide["kind"] == "guide" and im["kind"] == "observed"
            assert guide["wrong"] == im["wrong"] == 0 and im["checked"] == area
            assert guide["width"] == 320 and guide["height"] == 180 and guide["hist"] == {"4": 57600}
            row = dict(
                frame=job["first"] + i,
                observed=im["done"],
                guide=guide["done"],
                spp=(im["done"] + guide["done"]) / area,
            )
            row["hist"] = " ".join(
                f"{n}={v}" for n, v in sorted(im["hist"].items(), key=lambda a: int(a[0]))
            )
            rows.append(row)
    assert [row["frame"] for row in rows] == list(range(240))
    assert sum(x["observed"] + x["guide"] for x in rows) == info["valid_paths"]
    g.store(k + "-counts.csv", rows, verify)
    base = read(k + "-64")
    new = read(k)
    data = {}
    for role, stream in (("base", base), ("new", new)):
        assert stream["checks"]["veto"] == [] or not info["continuous"]
        t = [j for j in stream["jobs"] if j["code"] == 0]
        data[role] = dict(
            render=sum(j["seconds"] for j in stream["jobs"]),
            gpu_trace=sum(j["result"]["trace_ms"] for j in t) / 1e3,
            gpu_nn=sum(j["result"]["post_ms"] for j in t) / 1e3,
            failed_wall=sum(j["seconds"] for j in stream["jobs"] if j["code"]),
            encoder_visible=stream["wall"] - sum(j["seconds"] for j in stream["jobs"]),
            max_flash=max(stream["checks"]["bright"]),
            max_border=max(stream["checks"]["borders"]),
            wait=sum(m["wait"] for m in stream["locks"]),
        )
    summary = {
        k: info[k]
        for k in (
            "scene",
            "base",
            "wall",
            "speed",
            "avg_spp",
            "path_ratio",
            "base_retries",
            "retries",
            "valid_paths",
            "distribution",
        )
    }
    for role, values in data.items():
        summary.update({role + "_" + k: v for k, v in values.items()})
    groups = g.table(p / (k + "-quality.csv"))
    for group in ("main", "extra", "gate"):
        a, b = [row for row in groups if row["group"] == group]
        assert (a["method"], b["method"]) == ("base", "new")
        summary[group + "_psnr"] = float(b["psnr"]) - float(a["psnr"])
        summary[group + "_ssim"] = float(b["ssim"]) - float(a["ssim"])
        if group != "gate":
            summary[group + "_t"] = float(b["tmae"]) / float(a["tmae"])
        summary[group + "_roi"] = float(b["roi"]) - float(a["roi"])
        summary[group + "_pass"] = b["passed"]
    frames = g.table(p / (k + "-frames.csv"))
    assert len(frames) == 40
    deltas = {
        int(a["frame"]): float(b["psnr"]) - float(a["psnr"])
        for a, b in zip(frames[::2], frames[1::2], strict=True)
    }
    summary.update(
        lowest=min(deltas.values()),
        worst_psnr_frame=min(deltas, key=deltas.get),
        n_atleast_base=sum(x >= 0 for x in deltas.values()),
    )
    motion = g.table(p / (k + "-movement.csv"))
    assert len(motion) == 239
    assert (
        all(x[f"exact_{arm}_repeat"] == "False" for x in motion for arm in ("base", "new"))
        or not info["continuous"]
    )
    for label, boundary in (("seam", True), ("inside", False)):
        summary[label] = mean(float(x["delta"]) for x in motion if (int(x["frame"]) % 20 == 0) == boundary)
    summary["max_delta"] = max(float(x["delta"]) for x in motion)
    (result,) = g.table(p / (k + "-result.csv"))
    summary.update(continuous=result["continuous"], accepted=result["accepted"], ten_x=result["ten_x"])
    assert int(result["worst"]) == int(max(motion, key=lambda a: float(a["delta"]))["frame"])
    return summary


def diagnostics(verify):
    rows = []
    for f in sorted(p.glob("pilot*-tests.json")):
        tag = f.name.split("-")[0]
        meta = read(tag + "-tests")
        assert meta["exe"] == read(tag + "-build")["exe"]
        for k in keys:
            subset = [j for j in meta["cases"] if j["k"] == k]
            if not subset:
                continue
            hist = Counter()
            for job in subset:
                hist.update(job["hist"])
                assert (
                    job["total"]
                    == sum(int(n) * count for n, count in job["hist"].items()) + 20 * 320 * 180 * 4
                )
            assert sum(hist.values()) == len(subset) * 20 * area
            rows.append(
                dict(
                    test=tag,
                    scene=k,
                    groups=len(subset),
                    seconds=round(sum(j["wall"] for j in subset), 6),
                    actual_spp=sum(j["total"] for j in subset) / sum(hist.values()),
                    fraction2=hist["2"] / sum(hist.values()),
                    fraction4=hist["4"] / sum(hist.values()),
                    hist=" ".join(f"{n}={hist[n]}" for n in sorted(hist, key=int)),
                )
            )
    g.store("pilots.csv", rows, verify)


def verify_shas():
    for k in keys:
        video = read(k + "-review")
        assert q.sha(p / video["movie"]) == video["sha"]
        assert all(q.sha(p / s["file"]) == s["sha"] for s in video["stills"])
    frozen = read("frozen")
    assert all(q.sha(p / f) == sha for f, sha in frozen["code"].items())
    assert frozen["exe"] == read("candidate-build")["exe"] == read(frozen["selection"] + "-build")["exe"]


if __name__ == "__main__":
    verify = "--verify" in sys.argv
    diagnostics(verify)
    if "--pilots" not in sys.argv:
        verify_shas()
        g.store("summary.csv", [tables(k, verify) for k in keys], verify)

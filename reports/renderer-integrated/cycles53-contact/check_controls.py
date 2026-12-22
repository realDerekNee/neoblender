"""Compare unscaled receiver energy and hash unaffected frames. No timing claims."""
from pathlib import Path
import argparse
import json
import numpy as np
from rescore import load, pixels, sha, write


def raw_mean(f):
    buf = np.fromfile(f, "<f4").reshape(720, 1280, 3)
    assert np.isfinite(buf).all()
    return float(buf[608:704, 480:752].mean(dtype=np.float64))


def command_max(log):
    lines = log.read_text().splitlines()
    def entries(tag):
        return [json.loads(s.split(" ", 1)[1]) for s in lines if s.startswith(tag + " ")]
    trace = entries("NB_METAL_COMMANDS")
    guide = entries("NB_OIDN_COMMANDS")
    assert trace and guide and all(m["valid"] for m in trace + guide)
    peak = max(max(m["max_ms"] for m in trace), max(m["max_ns"] * 1e-6 for m in guide))
    assert 0 < peak
    return peak


def controls(run, out, extra):
    probes, results, excluded = [], [], []
    for case in ("orig", "12", "30", "48", "60", "same", "up", "down", "blackbody", "blackfoot", "black", "grey"):
        for dev in (("CPU", "GPU") if case == "orig" else ("GPU",)):
            doc = load(run / f"{case}-{dev}.json")
            assert doc["variant"] == case and doc["device"] == dev and doc["spps"] == 256
            assert [r["seed"] for r in doc["means"]] == [233, 9941]
            assert abs(np.mean([r["mean"] for r in doc["means"]]) - doc["mean"]) < 1e-12
            for sample in doc["means"]:
                probes.append(dict(case=case, device=dev, spp=256, **sample))
        pair = []
        for arm in ("baseline", "candidate"):
            folder = extra / (f"{arm}-1709" if case == "orig" else f"{case}_{arm}")
            log = folder / "native.log"
            if not log.is_file():
                excluded.append(dict(case=case, variant=arm, reason="no frame", peak_ms="", sha256=""))
                continue
            peak = command_max(log)
            if peak >= 100:
                rejected = list(folder.glob("*.f32"))
                excluded.append(dict(case=case, variant=arm, reason=">= 100 ms", peak_ms=peak,
                                     sha256=sha(rejected[0]) if len(rejected) == 1 else ""))
                continue
            f, = folder.glob("*.f32")
            avg = raw_mean(f)
            pair.append(dict(case=case, variant=arm, seed=1709, neo_linear=avg, cycles_metal=doc["mean"],
                             linear_difference=avg-doc["mean"], peak_ms=peak, sha256=sha(f)))
        if len(pair) == 2:
            results.extend(pair)
    if excluded:
        write(out / "incomplete.csv", excluded)
    write(out / "cycles-controls.csv", probes)
    write(out / "controls.csv", results)


def unaffected(run, out, candidate):
    comparisons = []
    for seed in (365, 2027, 7919):
        frames, receipts = [], []
        for arm in ("baseline", candidate):
            folder = run / f"{arm}-{seed}"
            rx = load(folder / "receipt.json")
            file, = folder.glob("*.f32")
            assert sha(file) == rx["file"] and rx["seed"] == seed and rx["scene"] == "phone_dark"
            assert 0 < rx["trace"] < 100 and 0 < rx["oidn"] < 100
            frames.append((np.fromfile(file, "<f4").reshape(720, 1280, 3), pixels(folder / "agx.png")))
            receipts.append(rx)
        a, b = receipts
        assert a["flags"] == b["flags"] and a["asset"] == b["asset"]
        diff = np.abs(frames[0][0]-frames[1][0])
        assert np.isfinite(diff).all()
        rgb = np.abs(frames[0][1].astype(int)-frames[1][1])
        comparisons.append(dict(scene="phone_dark", seed=seed, variant=candidate,
                                before=a["file"], after=b["file"],
                                changed_pixels=int(np.any(diff, axis=2).sum()), max_linear=float(diff.max()),
                                changed_rgb8=int(np.any(rgb, axis=2).sum()), max_rgb8=int(rgb.max()),
                                peak_ms=max(a["trace"], b["trace"], a["oidn"], b["oidn"])))
    write(out / "phone.csv", comparisons)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--phone", choices=["uv", "hit", "prior", "candidate"])
    p.add_argument("--extra", type=Path)
    a = p.parse_args()
    if a.phone:
        unaffected(a.run, a.out, a.phone)
    else:
        controls(a.run, a.out, a.extra)

"""Round four. No rendering or re-timing in this module. Archive every valid and failed quality point."""

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from glass_edge import Y, contrast_projection, profile_samples, summarize
from glass_equal import comparison, criteria, inputs
from glass_report import base, configs
from glass_score import evaluate
from run import out, size, trial_diagnostics
from score import csvfile, load

root = base / "r4"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def observed(folder):
    for j in sorted(folder.glob("*/results.json")):
        for r in json.loads(j.read_text()):
            w = r["w"]
            tag = r["tag"]
            # Stock profile (2 draws for warm vs first) is diagnostic only.
            legacy = tag in ("studio.t.p-st9-768-3-42-2", "studio.t-st9-768-10-42-2")
            if not ("-r4" in tag or legacy):
                continue
            assert r["device"] == "metal" and int(r["h"]) == int(w) * 9 // 16
            assert r["spp"] <= 3072 and r["first_ms"] > 0
            p = Path(r["png"])
            assert p.parent == j.parent and p.parent.name == tag
            diag = trial_diagnostics(j.parent / "render.log")
            assert "caustic-eye:" in diag and not any(
                marker in diag
                for marker in (
                    "InnocentVictim",
                    "DISCARD",
                    "GPU Hang",
                    "Metal retry",
                    "GPU path tracer unavailable",
                )
            )
            # First timings of later caps in a multi-cap process are not cold.
            valid = (
                r["denoise"]
                and r["denoiser"] == "oidn-quality-metal"
                and r["runs"] == 1
                and r["seed"] == 42
                and len(json.loads(j.read_text())) == 1
                and "NB_DUMP_AOV" not in r["flags"]
                and not legacy
            )
            yield (
                ("registered" if valid else "diagnostic", p, r["seed"], r["spp"], r["first_ms"], tag),
                r,
                diag,
            )


def profile(record, log):
    def number(regex, default=0.0):
        if record.get("part_seeds"):
            matches = re.findall(regex, log)
            return sum(map(float,matches)) if matches else default
        m = re.search(regex, log)
        return float(m.group(1)) if m else default

    def lap(label):
        return number(r"hb:\s+" + re.escape(label) + r"\s+([0-9.]+)\s+ms")

    count = int(number(r"nb: eye samples (\d+)"))
    kernel = lap("gpu kernel")
    guide = lap("gpu guide")
    cost = kernel - guide
    first = record["first_ms"]
    den = record.get("first_denoise_ms")
    prep = lap("eye pipeline") + lap("wf pipelines")
    return {
        "scene": record["scene"],
        "w": record["w"],
        "tag": record["tag"],
        "cap": record["spp"],
        "sha256": record.get("sha256", ""),
        "first_ms": round(first, 3),
        "cpu_bvh_ms": lap("bvh"),
        "metal_AS_ms": lap("gpu AS build"),
        "upload_ms": lap("upload"),
        "metal_init_ms": lap("metal init"),
        "metal_library_ms": lap("metal library") if "hb: metal library" in log else "",
        "adaptive_gpu_ms": lap("eye checks") if "hb: eye checks" in log else "",
        "eye_ns_ex_checks": round((cost - lap("eye checks")) * 1.0e6 / count, 5)
        if count and "hb: eye checks" in log
        else "",
        "eye_pso_ms": lap("eye pipeline"),
        "wf_pso_ms": lap("wf pipelines"),
        "before_walk_ms": lap("before walk"),
        "photon_pre_ms": number(r"pre_ms=([0-9.]+)"),
        "gpu_walk_ms": round(cost, 3),
        "aux_guide_ms": guide,
        "kernel_pct": round(100.0 * cost / first, 3) if kernel else "",
        "pso_pct": round(prep * 100.0 / first, 3) if prep else "",
        "sample_count": count or "",
        "mean_spp": round(count / (record["w"] * record["h"]), 4) if count else "",
        "ns_per_sample": round(cost * 1.0e6 / count, 5) if count and kernel else "",
        "denoise_ms": round(den, 3) if den is not None else "",
        "denoise_pct": round(100.0 * den / first, 3) if den is not None else "",
        "parallel_plan_ms": lap("parallel oidn"),
        "readback_ms": lap("readback"),
        "active_curve": " ".join(
            f"{end}={active}" for active, end in re.findall(r"nb: active (\d+)/\d+ after (\d+)", log)[:None if record.get("part_seeds") else 9]
        ),
    }


def key(row):
    return row["scene"], int(row["w"]), row["tag"], int(row["cap"])


def row_for(name, w, entry, reference, ref_file, ref_sha, cache):
    role, path, seed, cap, ms, tag = entry
    inp = sha(path)
    identity = (name, w, tag, cap)
    prev = cache.get(identity)
    if prev and prev["ref_sha"] == ref_sha and prev["png_sha"] == inp:
        score = {k: float(prev[k]) for k in list(prev)[list(prev).index("psnr") :]}
    else:
        score = evaluate(name, w, reference, load(path))
    return {
        "scene": name,
        "w": w,
        "role": role,
        "tag": tag,
        "seed": seed,
        "cap": cap,
        "first_ms": round(ms, 3),
        "ref": str(ref_file.relative_to(out)),
        "png": str(path.relative_to(out)),
        "ref_sha": ref_sha,
        "png_sha": inp,
        **score,
    }


def hd_edge(reference, frames, flanks):
    template = load(base / "edge/B.png") @ Y
    y = reference @ Y
    details = []
    for f in frames:
        im = load(out / f["png"]) @ Y
        pair = np.stack([y, im])
        rows, _ = profile_samples(pair, ["ref", "trial"], False, 3)
        ratios, height = contrast_projection(pair, template)
        assert height == 80 and len(rows) == 284
        samples = {(r["frame"], r["x"], r["side"]): r for r in rows}
        for (name, x, side), trial in samples.items():
            if name != "trial":
                continue
            ref = samples["ref", x, side]
            flanks.append(
                {
                    "tag": f["tag"],
                    "seed": f["seed"],
                    "x": x,
                    "side": side,
                    "right9": int(x >= 1249),
                    "ref_width": ref["edge10_90"],
                    "trial_width": trial["edge10_90"],
                    "delta_width": trial["edge10_90"] - ref["edge10_90"],
                    "delta_half": trial["half_pos"] - ref["half_pos"],
                    "peak_ratio": trial["peak"] / ref["peak"],
                    "slope_ratio": trial["max_slope"] / ref["max_slope"],
                }
            )
        for group, x0, x1 in (("all", 1063, 1273), ("right9", 1249, 1273), ("other62", 1063, 1246)):
            subset = [r for r in rows if x0 <= r["x"] <= x1]
            for item in summarize(subset):
                if item["frame"] == "trial":
                    details.append(
                        dict(tag=f["tag"], seed=f["seed"], group=group, **item, contrast_6px=ratios[1])
                    )
    return details


def comparison_rows(rows):
    for f in rows:
        if f["role"] not in ("registered", "previous", "original", "diagnostic"):
            continue
        cys = [r for r in rows if r["role"] == "cycles"]
        for a in comparison(cys + [{**f, "role": "registered"}]):
            a["role"] = f["role"]
            a["cap"] = f["cap"]
            if f["role"] == "diagnostic":
                a["ratio_if_qualified"] = ""
            yield a


def highest_passed(checks, tag):
    return max(
        (c for c in checks if c["tag"] == tag and c["ratio_if_qualified"] != ""),
        key=lambda c: int(c["cycles_cap"]),
        default=None,
    )


def run():
    root.mkdir(parents=True, exist_ok=True)
    profiles = []
    trials = []
    checks = []
    edges = []
    flanks = []
    windows = []
    cache = {key(row): row for row in read(root / "quality.csv")}
    for hd in (False, True):
        for n in configs:
            w = 1920 if hd else size(n)[0]
            entries = list(inputs(n, w))
            _, ref, seed, cap, _, _ = entries[0]
            assert seed == 117 and cap == 8192
            digest = sha(ref)
            target = load(ref)
            group = []
            for entry in entries[1:]:
                role = entry[0]
                prior = "followup" if n == "ring" else "registered"
                if role not in ("cycles", prior, "original-" + prior):
                    continue
                f = row_for(n, w, entry, target, ref, digest, cache)
                if role == prior:
                    f["role"] = "previous"
                elif role.startswith("original"):
                    f["role"] = "original"
                group.append(f)
            for entry, raw, diag in observed(base / str(w) / n):
                if raw["scene"] != n or raw["w"] != w:
                    raise ValueError(entry)
                profiles.append(profile(raw, diag))
                group.append(row_for(n, w, entry, target, ref, digest, cache))
            window = base / str(w) / n / "cycles/windowed.json"
            if hd and window.exists():
                data = json.loads(window.read_text())
                assert (
                    data["diagnostic"] and data["spp"] == 8192 and data["scene"] == n and data["seed"] == 42
                )
                assert data["sources"] == [f"strip{i}.json" for i in range(8)]
                for i, file in enumerate(data["sources"]):
                    info = json.loads((window.parent / file).read_text())
                    assert (info["stage"], info["count"], info["seed"], info["spp"]) == (
                        f"strip{i}",
                        8192,
                        42,
                        8192,
                    )
                    assert (
                        info["denoise"]
                        and abs(info["threshold"] - 0.010) < 1e-6
                        and info["device"] == "metal"
                    )
                entry = ("windowed", window.with_suffix(".png"), 42, 8192, 0.0, "windowed")
                q = row_for(n, w, entry, target, ref, digest, cache)
                q["first_ms"] = ""
                for v in group:
                    if v["role"] not in ("previous", "original", "registered"):
                        continue
                    diffs = {k: round(v[k] - q[k], 7) for k in criteria}
                    windows.append(
                        {
                            "scene": n,
                            "tag": v["tag"],
                            "sum_control_ms": data["sum_render_ms"],
                            "misses": " ".join(k for k in criteria if diffs[k] < 0),
                            **{"delta_" + k: diffs[k] for k in criteria},
                        }
                    )
                group.append(q)
            trials.extend(group)
            results = list(comparison_rows(group))
            checks.extend(results)
            if n == "water" and hd:
                edges = hd_edge(target, group, flanks)
            for f in group:
                if f["role"] == "cycles" or ("-r4" in f["tag"] and f["role"] != "original"):
                    best = highest_passed(results, f["tag"])
                    print(
                        n,
                        w,
                        f["tag"],
                        f["first_ms"],
                        *(f[k] for k in criteria),
                        (best["cycles_cap"], best["ratio_if_qualified"]) if best else "-",
                    )
    csvfile(root / "quality.csv", trials)
    csvfile(root / "profile.csv", profiles)
    csvfile(root / "five.csv", checks)
    csvfile(root / "edge.csv", edges)
    csvfile(root / "flanks.csv", flanks)
    csvfile(root / "windowed.csv", windows)


if __name__ == "__main__":
    run()

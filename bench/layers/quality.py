"""Compare timed films to a disjoint two-seed Cycles reference.

Scores use *individual* low-spp frames, never their averaged image. Both
reference images and both low-spp baselines keep all four source layers.
Run only after native EXR output, in a process separate from capture.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from compare import channel_scores, matte_scores, metrics
from composite import composite
from film import read_exr


FINAL = "Composite.Combined"
FG = "Foreground.Combined"
BG = "Background.Combined"
FOG = ["Fog_foreground.Combined", "Fog_background.Combined"]


def mean(a):
    return float(np.mean(a, dtype=np.float64))


def rms(a):
    return mean(np.square(a, dtype=np.float64)) ** 0.5


def pair(a, b):
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("unaligned or nonfinite pair")
    return (a * 0.5 + b * 0.5).astype(np.float32)


def error_budget(high, low):
    """Independent replicas estimate random and reproducible error separately.

    A and B are low-budget individual films, H is the mean of H0 and H1.
    E[(A-H)(B-H)] = bias^2 + Var(H) under independence. The unbiased
    squared estimate can be negative and is retained alongside its magnitude.
    """
    truth = pair(*high)
    level = rms(truth)
    if not level:
        raise ValueError("relative quality needs a nonzero reference")
    middle = pair(*low)
    residuals = [x - truth for x in low]
    floor = rms(high[0] - high[1]) * 0.5
    random = rms(low[0] - low[1]) / 2**0.5
    bias2 = mean(np.multiply(*residuals, dtype=np.float64)) - floor**2
    errors = [rms(e) for e in residuals]
    err = mean(np.square(errors)) ** 0.5
    # Cross-reference products remove the common MSE floor without
    # smoothing either engine. Keep signed estimates, even when negative.
    intrinsic = mean(np.multiply(*high, dtype=np.float64))
    cross = [mean(np.multiply(x-high[0], x-high[1], dtype=np.float64)) for x in low]
    separate = [mean([mean(np.square(x-h, dtype=np.float64)) for x in low])**.5 / rms(h)
                if rms(h) else None for h in high]
    row = dict(
        pixels=int(truth.size // truth.shape[-1]),
        ref_rms=level, ref_mean_noise_rms=floor, ref_mean_noise_rel=floor / level,
        ref_seed_gap_rel=2 * floor / level, seed_a_nrmse=errors[0] / level,
        seed_b_nrmse=errors[1] / level, individual_nrmse=err / level, individual_rmse=err,
        single_noise_rel=random / level, systematic_mse_rel=bias2 / level**2,
        systematic_rms_rel=max(0, bias2)**0.5 / level,
        ref_a_nrmse=separate[0], ref_b_nrmse=separate[1],
        cross_mse_rel=mean(cross) / intrinsic if intrinsic > 0 else None,
        cross_nrmse=(max(0, mean(cross)) / intrinsic)**.5 if intrinsic > 0 else None,
        reference_share_of_mse=floor**2 / err**2 if err else None,
        signed_energy_delta=mean(middle - truth) / mean(truth) if mean(truth) else None,
        reference_mean=mean(truth), actual_mean=mean(middle),
    )
    for ch, key in enumerate("rgb"[:truth.shape[-1]]):
        row[key + "_delta"] = mean(middle[..., ch] - truth[..., ch])
    return row


def box_average(a, side=8):
    h, w, c = a.shape
    h, w = h // side, w // side
    return a[:h*side, :w*side].reshape(h, side, w, side, c).mean((1, 3))


def regions(high):
    h, w = high[0][FINAL].shape[:2]
    if w < 960 or w != 2*h:
        raise ValueError("use the original 2:1 camera, at least 960 pixels wide")
    y, x = np.ogrid[:h, :w]
    x, y = (x + .5) * 960 / w, (y + .5) * 480 / h
    # Source-layer coordinates before the compositor's horizontal flip.
    def rect(x0, y0, x1, y1):
        return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)

    yield "composite", FINAL, None
    yield "foreground", FG, None
    yield "face", FG, rect(324, 155, 486, 305)
    yield "cheek", FG, rect(363, 258, 422, 288)
    yield "ponytail", FG, rect(102, 86, 174, 207)
    yield "hand", FG, rect(585, 376, 688, 397)
    yield "background", BG, None
    yield "foliage", BG, rect(455, 267, 586, 418)
    for k in FOG:
        name = k.split(".")[0]
        yield name, k, None
        coverage = high[0][name+".Depth"][..., 0] < 1e9
        ring = binary_dilation(coverage, iterations=3) ^ binary_erosion(coverage, iterations=3)
        if np.any(ring):
            yield name+"_edge", k, ring


def stability(high):
    for name, key, mask in regions(high):
        a, b = (r[key][..., :3] for r in high)
        if mask is not None:
            a, b = a[mask], b[mask]
        truth = pair(a, b)
        norm = rms(truth)
        if not norm:
            continue
        scale = rms(a-b) * .5 / norm
        def block_noise(side):
            if mask is None:
                return .5 * rms(box_average(a-b, side)) / rms(box_average(truth, side))
        yield dict(region=name, mean_noise_rel=scale, seed_gap_rel=2*scale,
                   energy_gap=(mean(a)-mean(b))/mean(truth) if mean(truth) else None,
                   block2_noise_rel=block_noise(2), block4_noise_rel=block_noise(4),
                   block8_noise_rel=block_noise(8), noise_lt_6pct=scale <= .06)


def ranking_distance(high, paired):
    """Smallest change in reference RMS which can tie two single-image MSEs.

    The shared quadratic term cancels. The signed distance from H to
    the bisector is positive on the Neo side. This geometric margin is
    deterministic. Half the reference difference is only a noise estimate.
    """
    h = pair(*high).astype(np.float64)
    norm = rms(h)
    random = .5*rms(high[0].astype(np.float64)-high[1])
    out = {}
    for label, n, c in zip(("a", "b"), paired["Neo"], paired["Cycles"], strict=True):
        diff = c.astype(np.float64) - n
        separation = rms(diff)
        distance = mean(diff*(diff*.5+n-h))/separation if separation else None
        out["margin_"+label+"_rel"] = distance/norm if distance is not None and norm else None
        out["margin_"+label+"_floors"] = distance/random if distance is not None and random else None
    return out


def compare_pairs(name, high, paired):
    rows = {engine: error_budget(high, frames) for engine, frames in paired.items()}
    neo, cy = rows["Neo"], rows["Cycles"]
    # The common reference energy cancels in the difference of squared
    # errors. Keep individual trials against both references, so a swap
    # cannot hide a reversal for one seed behind a pooled score.
    gaps = [mean(np.square(n-h, dtype=np.float64)) - mean(np.square(c-h, dtype=np.float64))
            for n, c in zip(paired["Neo"], paired["Cycles"], strict=True) for h in high]
    margin = ranking_distance(high, paired)
    for engine, row in rows.items():
        yield dict(region=name, engine=engine, **row,
                   error_pass=neo["individual_nrmse"] <= cy["individual_nrmse"],
                   ref_a_pass=neo["ref_a_nrmse"] <= cy["ref_a_nrmse"],
                   ref_b_pass=neo["ref_b_nrmse"] <= cy["ref_b_nrmse"],
                   both_seeds_pass=all(neo[k] <= cy[k] for k in ("seed_a_nrmse", "seed_b_nrmse")),
                   noise_pass=neo["single_noise_rel"] <= cy["single_noise_rel"],
                   bias_pass=neo["systematic_rms_rel"] <= cy["systematic_rms_rel"],
                   quality_pass=(max(gaps) <= 0 and neo["single_noise_rel"] <= cy["single_noise_rel"]
                                 and neo["systematic_rms_rel"] <= cy["systematic_rms_rel"]),
                   all_four_pass=max(gaps) <= 0,
                   worst_gap_mse=max(gaps), best_gap_mse=min(gaps), **margin)


def mask_scores(name, key, mask, high, paired):
    """Depth membership and continuous alpha measure different edges."""
    for suffix in ("alpha", "depth"):
        def values(frame):
            if suffix == "depth":
                return (frame[key.replace(".Combined", ".Depth")][..., 0] < 1e9).astype(float)
            return frame[key][..., 3].astype(float)
        target = pair(*map(values, high))[mask]
        for engine, frames in paired.items():
            for i, frame in enumerate(frames):
                sample = values(frame)[mask]
                # A thin matte can be entirely below 50% opacity. Compare
                # continuous coverage and low-alpha support, too.
                threshold = .01 if suffix == "alpha" else .5
                expected, actual = target > threshold, sample > threshold
                union = np.count_nonzero(expected | actual)
                yield dict(region=name, channel=suffix, engine=engine, replica=i,
                           coverage=mean(sample), reference=mean(target), mae=mean(abs(sample-target)),
                           rmse=rms(sample-target), mismatch=mean((sample > .5) != (target > .5)),
                           support_threshold=threshold, support_mismatch=mean(expected != actual),
                           support_iou=np.count_nonzero(expected & actual)/union if union else None)


def csv_file(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_passes(rows):
    """Match each test seed and reference seed before averaging any diagnostics."""
    table = {}
    for r in rows:
        key = (r["seed"], r["ref_seed"])
        metric = "mismatch" if r["status"] == "bit comparison" else "mae"
        pair = table.setdefault((r["pass_name"], metric), {}).setdefault(key, {})
        if r["engine"] in pair:
            raise ValueError("duplicate pass measurement")
        pair[r["engine"]] = float(r[metric]) if r.get(metric) not in (None, "") else None
    for (name, metric), measurements in table.items():
        paired = [row for row in measurements.values()
                  if all(row.get(e) is not None for e in ("Cycles", "Neo"))]
        result = dict(pass_name=name, metric=metric, pairs=len(paired),
                      wins_or_ties=sum(row["Neo"] <= row["Cycles"] for row in paired))
        for engine in ("Cycles", "Neo"):
            result[engine] = mean([row[engine] for row in paired]) if paired else None
        yield result


def reference(paths):
    settings = [json.loads((d/"reference.json").read_text()) for d in paths]
    fixed = ("frame", "blender", "size", "layers", "denoise", "adaptive", "compositor", "metal_devices")
    if any(a[k] != settings[0][k] for a in settings for k in fixed):
        raise ValueError("reference settings differ")
    if len({a["seed"] for a in settings}) != len(settings) or len({a["samples"] for a in settings[:2]}) != 1:
        raise ValueError("distinct seeds and equal reference budgets required")
    if (settings[0]["samples"] < 512 or settings[0]["size"][0] < 960
            or settings[0]["denoise"] or settings[0]["adaptive"] or not settings[0]["compositor"]):
        raise ValueError("reference requires 960+, 512+ spp, compositor and fixed raw samples")
    graph = json.loads((paths[0]/"graph.json").read_text())
    images = []
    for d, meta in zip(paths, settings, strict=True):
        other = json.loads((d/"graph.json").read_text())
        if "source_sha256" not in graph:
            # The older 512-spp reference lacks the digest. The mixed set
            # is verified against the original file and logs in check_source.
            other.pop("source_sha256", None)
        if other != graph:
            raise ValueError("source graph mismatch")
        x = read_exr(d/"cycles.exr")
        x[FINAL] = read_exr(d/"blender.exr")[""]
        if list(x[FINAL].shape[1::-1]) != meta["size"]:
            raise ValueError("reference resolution mismatch")
        if images and set(x) != set(images[0]):
            raise ValueError("reference channel inventory mismatch")
        images.append(x)
    if np.array_equal(images[0][FINAL], images[1][FINAL]):
        raise ValueError("seed change produced identical composite")
    return settings, images, graph


def times(settings, trials, wall=False):
    for meta in settings:
        yield dict(engine="Cycles", seed=meta["seed"], spp=meta["samples"],
                   render_save_seconds=meta["render_and_save_seconds"],
                   cold_seconds=meta.get("cold_seconds"))
    for folder, meta in zip(trials, settings[2:], strict=True):
        prefix, seed = folder.name.rsplit("-", 1)
        if int(seed) != meta["seed"]:
            raise ValueError("timing directory has wrong seed")
        t = (json.loads((folder / "cold.json").read_text()) if wall else
             json.loads((folder.parent / f"{prefix}-timings.json").read_text())[seed])
        spp = 16 if wall else meta["samples"]
        if wall and (t["engine"], t["seed"], t["spp"]) != ("Neo", int(seed), spp):
            raise ValueError("wrong cold frame receipt")
        capture = trace = 0.
        if len(t["layers"]) != len(meta["layers"]) or not t["assembly_seconds"] > 0:
            raise ValueError("missing timed layers or assembly")
        graph = json.loads((folder/"graph.json").read_text())
        ids = [i for i, row in enumerate(graph["layers"]) if row["enabled"]]
        if len(ids) != len(t["layers"]):
            raise ValueError("capture and timing inventories differ")
        for i, layer in enumerate(t["layers"]):
            job = layer["capture"]
            if (job["job"]["view_layer"] != meta["layers"][i]
                    or layer["seed"] != meta["seed"] or layer["spp"] != spp
                    or layer != json.loads((folder/str(ids[i])/"time.json").read_text())
                    or not (job["seconds"] > 0 and layer["trace_seconds"] > 0)):
                raise ValueError("unmatched assembled timing")
            capture += job["seconds"]
            trace += layer["trace_seconds"]
            yield dict(engine="Neo", layer=meta["layers"][i], seed=int(seed), spp=spp,
                       capture_seconds=job["seconds"], trace_save_seconds=layer["trace_seconds"],
                       capture_peers=len(job["other_render_pids"]), trace_peers=len(layer["other_render_pids"]))
        cold = t["cold_seconds"] if wall else capture+trace+t["assembly_seconds"]
        if wall:
            if not cold >= capture + trace + t["assembly_seconds"] or not meta["cold_seconds"] > 0:
                raise ValueError("invalid time interval for cold frame")
            if not meta["cold_seconds"] >= meta["render_and_save_seconds"]:
                raise ValueError("Cycles cold time excludes work")
        yield dict(engine="Neo", seed=int(seed), spp=spp, capture_seconds=capture,
                   trace_save_seconds=trace, assemble_seconds=t["assembly_seconds"],
                   cold_seconds=cold, other_seconds=cold-capture-trace-t["assembly_seconds"],
                   cycles_samples=meta["samples"] if wall else None,
                   cycles_cold_seconds=meta["cold_seconds"] if wall else None,
                   cycles_over_budget=meta["cold_seconds"]/cold-1. if wall else None,
                   within_five_percent=abs(meta["cold_seconds"]/cold-1.) <= .05 if wall else None,
                   replay_seconds=trace+t["assembly_seconds"])


def check_source(graph, refs, trials, legacy_source):
    """Early Blender logs predate writing the source digest to graph.json."""
    verified = dict(graph)
    if "source_sha256" not in verified:
        if not legacy_source:
            raise ValueError("old Cycles snapshots need --legacy-source and original logs")
        path = legacy_source.resolve(strict=True)
        for d in refs:
            log = (d/"cycles.log").read_text(errors="replace").splitlines()
            blends = [s.split("Read blend: ", 1)[-1] for s in log if "Read blend: " in s]
            if blends != [f'"{path}"']:
                raise ValueError("original Blender log names another scene")
        with path.open("rb") as f:
            verified["source_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    for d in refs:
        ref = json.loads((d/"graph.json").read_text())
        if "source_sha256" in ref and ref != verified:
            raise ValueError("Cycles source digest differs")
    if any(json.loads((d/"graph.json").read_text()) != verified for d in trials):
        raise ValueError("native and Cycles manifests differ")
    return verified


def graph_checks(out, settings, images, graph):
    graph_scores, node_scores = [], []
    for meta, img in zip(settings, images, strict=True):
        seen = Counter()
        def inspect_output(name, socket, value):
            if isinstance(value, np.ndarray) and value.ndim == 3 and value.shape[-1] >= 3:
                rgb = value[..., :3]
                node_scores.append(dict(seed=meta["seed"], spp=meta["samples"], name=name,
                                        socket=socket, mean=mean(rgb), rms=rms(rgb), peak=float(rgb.max())))
        replay = composite(graph, {k: v for k, v in img.items() if k != FINAL}, seen, inspect_output=inspect_output)
        graph_scores.append(dict(seed=meta["seed"], spp=meta["samples"], **metrics(replay[..., :3], img[FINAL][..., :3])))
    csv_file(out/"graph.csv", graph_scores)
    csv_file(out/"nodes.csv", node_scores)


def paired_films(graph, trials, settings, images, wall):
    paired = {"Cycles": images[2:], "Neo": []}
    binaries = set()
    for d, meta in zip(trials, settings[2:], strict=True):
        report = json.loads((d/"layer-report.json").read_text())
        if (report["transport"] != "Metal" or [r["layer"] for r in report["enabled"]] != meta["layers"]
                or report["frame"] != meta["frame"]):
            raise ValueError("unexpected layer or transport")
        for i, layer in enumerate(graph["layers"]):
            if not layer["enabled"]:
                continue
            runtime = json.loads((d / str(i) / "time.json").read_text())
            binaries.add(runtime["renderer_sha256"])
            src = runtime["capture"]
            if (src["source_sha256"] != graph["source_sha256"]
                    or src["job"]["view_layer"] != layer["name"]
                    or src["job"]["height"] != meta["size"][1] or runtime["trace_seconds"] <= 0):
                raise ValueError("timing record belongs to another capture")
            expected_spp = 16 if wall else meta["samples"]
            if (runtime["seed"], runtime["spp"]) != (meta["seed"], expected_spp):
                raise ValueError("timed run does not match baseline seed and samples")
        native = read_exr(d/"neo.exr")
        if not set(images[0]).issubset(native):
            raise ValueError("missing source passes")
        paired["Neo"].append(native)
    if len(binaries) != 1:
        raise ValueError("mixed native binaries")
    return paired


def pass_checks(out, settings, high, paired):
    passes = []
    for label, frames in paired.items():
        for idx, img in enumerate(frames):
            for hi, ref in enumerate(high):
                for row in (*channel_scores(img, ref), *matte_scores(img, ref)):
                    passes.append(dict(engine=label, seed=settings[idx+2]["seed"],
                                       ref_seed=settings[hi]["seed"], **row))
    csv_file(out/"passes.csv", passes)
    csv_file(out/"pass-pairs.csv", summarize_passes(passes))


def score(out, refs, trials=None, legacy_source=None, wall=False):
    out.mkdir(parents=True, exist_ok=True)
    settings, images, graph = reference(refs)
    high = images[:2]
    csv_file(out/"reference.csv", stability(high))
    graph_checks(out, settings, images, graph)
    if not trials:
        return
    graph = check_source(graph, refs, trials, legacy_source)
    if len(images) != 4 or (not wall and settings[2]["samples"] != settings[3]["samples"]):
        raise ValueError("two matched low-spp baselines required")
    if any(not 0 < m["samples"] < settings[0]["samples"] for m in settings[2:]):
        raise ValueError("reference needs more samples than the timed runs")
    paired = paired_films(graph, trials, settings, images, wall)
    receipts = list(times(settings, trials, wall))
    csv_file(out/"timing.csv", receipts)
    in_budget = [row["within_five_percent"] for row in receipts if wall and "within_five_percent" in row]
    pass_checks(out, settings, high, paired)
    results, blocks, masks = [], [], []
    for name, key, mask in regions(high):
        def cut(group):
            return [x[key][..., :3] if mask is None else x[key][..., :3][mask] for x in group]
        results.extend(compare_pairs(name, cut(high), {k: cut(v) for k, v in paired.items()}))
        if mask is None:
            for side in (4, 8):
                def pool(frames):
                    return [box_average(im, side) for im in cut(frames)]
                rows = compare_pairs(name, pool(high), {k: pool(v) for k, v in paired.items()})
                blocks.extend(dict(side=side, **r) for r in rows)
        if key != FINAL:
            masks.extend(mask_scores(name, key, mask if mask is not None else Ellipsis, high, paired))
    if wall:
        for row in results + blocks:
            row["time_match"] = len(in_budget) == 2 and all(in_budget)
            row["equal_time_pass"] = row["quality_pass"] and row["time_match"]
    csv_file(out/"quality.csv", results)
    csv_file(out/"blocks.csv", blocks)
    csv_file(out/"masks.csv", masks)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--high", nargs=2, type=Path, required=True)
    p.add_argument("--low", nargs=2, type=Path)
    p.add_argument("--neo", nargs=2, type=Path)
    p.add_argument("--legacy-source", type=Path, help="verify older unsigned manifests with the blend and logs")
    p.add_argument("--wall", action="store_true", help="use full cold-frame receipts and independently timed Cycles spp")
    a = p.parse_args()
    if bool(a.low) != bool(a.neo):
        p.error("provide both --low and --neo for timed comparisons")
    score(a.out, a.high + (a.low or []), a.neo, a.legacy_source, wall=a.wall)

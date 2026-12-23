"""Compare matched raw linear probes, including tails and the two independent bias switches."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from compare_probes import buffers, concentration
from scipy.ndimage import convolve, median_filter

PROFILES = {
    "scene": (False, False),
    "physical": (True, True),
    "no-indirect": (True, False),
    "no-glossy": (False, True),
}


def validate(jobs):
    if set(jobs) != {(e, p) for e in ("cycles", "neo") for p in PROFILES}:
        raise ValueError("need both engines and all four transport profiles")
    first = jobs["cycles", "scene"]
    for (engine, profile), j in jobs.items():
        if j["profile"] != profile or j["applied_profile"] != profile or not j["ref"] or not j["probe"]:
            raise ValueError(f"{engine} invalid probe profile {profile}")
        if any(
            j[k] != first[k]
            for k in ("name", "height", "width", "spp", "seeds", "exposure", "source_controls")
        ):
            raise ValueError(f"{engine} unmatched camera, seed, budget or source settings")
        d, i, g = j["source_controls"]
        drop_i, drop_g = PROFILES[profile]
        if not np.isfinite([d, i, g]).all() or j["controls"] != [d, 0 if drop_i else i, 0 if drop_g else g]:
            raise ValueError(f"{engine} effective controls do not match {profile}")
        if (
            len(j["seeds"]) != 2
            or len(set(j["seeds"])) != 2
            or j.get("no_walk")
            or j.get("diffuse") is not None
            or j.get("experiment")
            or j.get("region")
        ):
            raise ValueError("expected two independent full-film raw renders without ablations")
        if (
            j.get("tree", "scene") != "scene"
            or j.get("pattern", "scene") != "scene"
            or j.get("light_sampling", "auto") != "auto"
            or not j.get("smooth_falloff", True)
            or j.get("mute_light")
            or j.get("no_lamp_mis")
            or j.get("denoise")
            or j.get("denoiser", "none") != "none"
        ):
            raise ValueError("unexpected lighting override or denoising")


def spikes(rgb):
    m = rgb.mean(-1, dtype=np.float64)
    mask = (m > 8 * median_filter(m, size=3)) & (m > 2 * m.mean()) & (m > 1.0e-4)
    isolated = mask & (convolve(mask.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") == 1)
    return int(isolated.sum())


def measure(scene, folders, spp):
    jobs = {
        (e, p): json.loads((path / f"{e}_probe{spp}.json").read_text())
        for e in ("cycles", "neo")
        for p, path in zip(PROFILES, folders, strict=True)
    }
    validate(jobs)
    rows = {}
    for (e, p), j in jobs.items():
        path = folders[list(PROFILES).index(p)]
        a, b = [buffers(path / f"{e}_probe{spp}-{i}.aov")[0] for i in range(2)]
        if (
            a.shape != b.shape
            or a.shape != (j["height"], j["width"], 3)
            or not np.isfinite([a, b]).all()
            or np.array_equal(a, b)
            or j["spp"] != spp
            or j["name"] != scene
        ):
            raise ValueError(path)
        delta = (a - b) ** 2 * 0.5
        ma, mb = [float(x.mean(dtype=np.float64)) for x in (a, b)]
        rows[e, p] = dict(
            scene=scene,
            engine=e,
            profile=p,
            spp=spp,
            seeds=j["seeds"],
            width=j["width"],
            height=j["height"],
            exposure=j["exposure"],
            direct=j["controls"][0],
            indirect=j["controls"][1],
            blur=j["controls"][2],
            mean_a=ma,
            mean_b=mb,
            mean=0.5 * (ma + mb),
            raw_rms=np.sqrt(delta.mean(dtype=np.float64)),
            peak=max(a.max(), b.max()),
            isolated_a=spikes(a),
            isolated_b=spikes(b),
            **concentration(delta),
        )
    for (e, p), row in rows.items():
        row["vs_physical_pct"] = 100 * (row["mean"] / rows[e, "physical"]["mean"] - 1)
        row["vs_cycles_pct"] = 100 * (row["mean"] / rows["cycles", p]["mean"] - 1)
    return rows.values()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("folders", nargs=4, help="rounds for source, both off, indirect off, glossy off")
    p.add_argument("--scenes", nargs="+", default=["classroom", "monster", "flat", "fur"])
    p.add_argument("--spp", type=int, default=32)
    args = p.parse_args()
    rows = []
    for scene in args.scenes:
        for r in measure(scene, [Path("target/production") / scene / d for d in args.folders], args.spp):
            rows.append(r)
            print(
                scene,
                r["engine"],
                r["profile"],
                *(round(r[k], 5) for k in ("mean", "raw_rms", "vs_physical_pct", "vs_cycles_pct")),
                flush=True,
            )
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

import sys
sys.path.insert(0,'bench/integrated')
"""Separate untimed linear-light passes on the same integrated source and settings."""

import csv
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from locked import REPORT, ROOT, locked
WORK = ROOT / ".integrate/r7-r12/.audit"
from PIL import Image
from scipy.ndimage import convolve, median_filter
from stills import digest, reference
from scene_profile import from_file, flag, require_effective, require_saved, require_parts

PROBES = WORK / "target/release/examples"
BASE = ROOT / "target/energy12"


def trial(group, tag, cmd, params, image, ref):
    if tag in records:
        return
    raw = BASE / f"{tag}.f32"
    log = out / f"{tag}.log"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "BENCH_", "HB_"))}
    env.update({k: str(v) for k, v in params.items()})
    env.update(NB_PHYSICS_REFERENCE="0", PHYS_HDR=str(raw), NB_BENCH_MEASURE_LAUNCH="1")
    if raw.exists():
        raw.unlink()
    job = locked(cmd, env=env, capture_output=True, text=True)
    log.write_text(job.stderr + "\n" + job.stdout)
    job.check_returncode()
    if group in ("classroom", "monster"):
        probe, = [json.loads(s[7:]) for s in job.stdout.splitlines() if s.startswith("RESULT ")]
        require_saved(from_file(dest, group), dict(profile="scene", **probe))
    else:
        require_effective(job.stderr, from_file(dest, group))
    x = np.fromfile(raw, "<f4").reshape(ref.shape).astype(float)
    assert np.isfinite(ref).all() and np.isfinite(x).all()
    # Match the source probe's top-left origin and signed RGB energy.
    avg = x.mean(axis=(0, 1))
    truth = ref.mean(axis=(0, 1), dtype=np.float64)
    bias = 100 * (avg / truth - 1)
    y = x.mean(axis=-1)
    mask = (y > 8 * median_filter(y, size=3)) & (y > 2 * y.mean()) & (y > 1e-4)
    spikes = (mask & (convolve(mask.astype(int), np.ones((3, 3), int), mode="constant") == 1)).sum()
    diff = np.abs(
        np.asarray(Image.open(image[0]).convert("RGB"), np.int16)
        - np.asarray(Image.open(image[1]).convert("RGB"), np.int16)
    )
    records[tag] = {
        "scene": group,
        "NB_PHYSICS_REFERENCE": 0,
        "profile_sha256": digest(dest / ("volume-controls.json" if group == "volume" else "saved-controls.json")),
        "head": (dest / "revision.txt").read_text().strip(),
        "trial": tag,
        "ref_mean": truth.mean(),
        "mean": avg.mean(),
        "mean_pct": 100 * (avg.mean() / truth.mean() - 1),
        "worst_pct": max(abs(bias)),
        "red_pct": bias[0],
        "green_pct": bias[1],
        "blue_pct": bias[2],
        "nonfinite": 0,
        "negative": (x < -1e-6).sum(),
        "isolated": spikes,
        "repeat_mae": diff.mean(),
        "repeat_max": diff.max(),
        "linear_sha256": digest(raw),
    }
    print(tag, records[tag]["mean_pct"], spikes, records[tag]["repeat_mae"], flush=True)
    with (out / "energy.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=records[tag].keys())
        w.writeheader()
        w.writerows(records.values())
    backup = ROOT / ".integrate/r12-cross" / "linear"
    backup.mkdir(exist_ok=True,parents=True)
    shutil.copy2(raw, backup / raw.name)
    raw.unlink()


def stills(only=None):
    for p in sorted((dest / "stills").glob("*/result.json")):
        item = json.loads(p.read_text())
        if not item["flags"]:
            continue
        r = item["row"]
        name = r["scene"]
        if only is not None and name != only:
            continue
        # A single new draw. The probe writes the beauty immediately before display.
        cmd = list(item["command"])
        cmd[0] = PROBES / "gpu_bench"
        cmd[-2:] = ["1", BASE]
        assert digest(r["png"]) == item["png_sha256"]
        if name == "water":
            ref = np.load(dest / "reference/water/linear.npy")
        else:
            png = reference(dest / "stills", name)
            if digest(png) != item["ref_sha256"]:
                raise ValueError(f"reference drift for {name}")
            ref = np.load(png.with_suffix(".npy"))
        trial(name, p.parent.name, cmd, item["flags"], [r["png"], BASE / Path(r["png"]).name], ref)


def volume():
    p = dest / "volume"
    inp = BASE / "035.nb"
    shutil.copyfile(p / "035.nb", inp)
    folder = ROOT / "target/vol2/hero" / ("phone-" + dest.name)
    if json.loads((folder / "inputs.json").read_text())["head"] != (dest / "revision.txt").read_text().strip():
        raise ValueError("volume replay/reference source mismatch")
    ref = np.load(folder / "mean.npy")[::-1]
    flags = {
        "NB_RENDER_CORE": 1,
        "NB_WAVEFRONT": 0,
        "NB_VOLUME_PROFILE": "scene",
        "NB_ADAPTIVE": 0.01,
        "NB_SCENE_TRANSPORT": flag(from_file(dest, "volume")),
        "NB_CORE_FOCUS": 80,
        "NB_CORE_PACK": 1,
        "NB_DENOISER": "quality",
        "DENOISE": 1,
        "RAYON_NUM_THREADS": 4,
    }
    trial(
        "volume",
        "volume",
        [PROBES / "volume_frames", "1920", "640", inp],
        flags,
        [p / "035.png", BASE / "035.png"],
        ref,
    )


# a212db9b: the neighborhood pilot needs eligible wavefront geometry.
# Fixed prepared stills may use the same packed auxiliary and joint filter
# without changing the path budget or forcing an unsupported trace kernel.
JOINT_FLAGS = dict(NB_CORE_AUX="packed", NB_CORE_NET="joint-full", NB_CORE_OIDN_BATCH=1,
                   NB_CORE_NEIGHBOR=1, NB_CORE_CHECK_EARLY=1, NB_ADAPTIVE_MIN=1,
                   NB_CORE_LOW_AUX=1, NB_CORE_TILE_ADAPT=1)


def replay_flags(job):
    # The production runner injects the portal proposal for the timed shot.
    # trial() removes inherited NB_ variables before starting the linear probe.
    flags = {"NB_RENDER_CORE": 1, "NB_ADAPTIVE": 0, "RAYON_NUM_THREADS": 5}
    flags.update(NB_CLAMP_INDIRECT=int(job["controls"][1]>0),NB_FILTER_GLOSSY=int(job["controls"][2]>0))
    if job.get("band_policy") == "small":
        flags["NB_CORE_BANDS"] = "small"
    if job.get("paced") is True:
        flags["NB_CORE_PACED"] = 1
    if job.get("joint"):
        if job["denoiser"] != "oidn-full-joint-metal":
            raise ValueError("joint profile did not execute on Metal")
        flags.update(JOINT_FLAGS)
    if job["light_sampling"] != "auto":
        flags["NB_STILL_GLOBAL_LIGHTS"] = job["light_sampling"]
    if job["sun_sampling"] != "split":
        flags["NB_STILL_SUN"] = job["sun_sampling"]
    return flags


def production(only=None):
    sys.path.insert(0, str(ROOT / "bench/production"))


    for name in ("classroom", "monster"):
        if only and name != only:
            continue
        p = ROOT / "target/production" / name / ("int" + dest.name[1:])
        if not (p / "cycles_512r.json").is_file():
            continue
        meta = json.loads((p / "cycles_512r.json").read_text())
        ref = np.zeros((meta["height"], meta["width"], 3))
        for k in range(meta["parts"]):
            a = np.fromfile(p / f"cycles_512r.{k}.linear", "<f8").reshape(*ref.shape[:2], 4)
            ref += a[::-1, :, :3] / meta["chunks"]
        for path in sorted(p.glob("neo_[0-9]*.json")):
            job = json.loads(path.read_text())
            saved = from_file(dest, name)
            require_parts(saved, p, meta)
            require_saved(saved, meta, job)
            suffix = path.stem.removeprefix("neo_")
            tag = "integrated_energy_" + suffix
            job.update(tag=tag, runs=1)
            cmd = [PROBES / "production", json.dumps(job)]
            trial(
                name,
                name + suffix,
                cmd,
                replay_flags(job),
                [path.with_suffix(".png"), p / (tag + ".png")],
                ref,
            )


if __name__ == "__main__":
    assert (WORK/"integrated12.sha").read_text().strip()==(REPORT/"integrated/r12/revision.txt").read_text().strip()
    BASE.mkdir(exist_ok=True, parents=True)
    dest = REPORT / "integrated" / sys.argv[1]
    out = dest / "linear"
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    if (out / "energy.csv").exists():
        with (out / "energy.csv").open() as fh:
            records = {r["trial"]: r for r in csv.DictReader(fh)}
    for stage in sys.argv[2:]:
        if stage in ("phone_dark", "perfume_glass", "speaker_light", "water"):
            stills(only=stage)
        elif stage in ("classroom", "monster"):
            production(only=stage)
        else:
            {"stills": stills, "volume": volume, "production": production}[stage]()

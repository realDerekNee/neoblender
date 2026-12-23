"""Compare isolated BSSRDF and smoke responses at the original pixel scale.

Only the diagnostic copies use a render border. Never input reference films
to either renderer. Score the paired response from the archived float images.
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from official import asset, scripts_allowed
from run import BLENDER, ROOT, guarded

BORDERS = {
    "spring-skin": ("spring", "sss", [816, 208, 160, 192]),
    "junk-skin": ("junk", "sss", [1312, 384, 160, 128]),
    "junk-smoke": ("junk", "medium", [464, 560, 144, 176]),
}
SEEDS = [26987, 70853]


def description(name, source, spp):
    key, probe, roi = BORDERS[name]
    folder = ROOT / "r4" / source / key
    spec = json.loads((folder / "native.json").read_text())
    path = asset(key).resolve()
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    record = json.loads((folder / "result.json").read_text())
    if (
        record["sha256"] != digest
        or scripts_allowed(key, path, digest)
        or record["args"].get("edits")
        or (folder / "delta.json").exists()
    ):
        raise ValueError("original capture required")
    names = set()
    for m in spec["materials"]:
        g = m["node_graph"]
        for kind, _, sockets in g["leaves"]:
            if kind == 0 and sockets[26]:
                profile = g["ops"][sockets[27]]
                assert profile[0] == "combine" and g["ops"][profile[2][0]][3][0][0] == 5
                names.add(m["name"])
    assert names
    return (
        folder,
        spec,
        {
            "probe": probe,
            "name": name,
            "roi": roi,
            "frame": spec["frame"],
            "size": [spec["width"], spec["height"]],
            "source": source,
            "key": key,
            "blend": str(path),
            "sha256": digest,
            "sss": sorted(names),
            "spp": spp,
            "seeds": SEEDS,
            "modes": ["original", "off"] + (["varying"] if probe == "medium" else []),
        },
    )


def call(cmd, folder, env=None):
    folder.mkdir(exist_ok=False, parents=True)
    stats = guarded(cmd, folder, watch_compiler=True, timeout=600, child_env=env)
    (row,) = [
        json.loads(t[7:])
        for t in (folder / "run.log").read_text().splitlines()
        if t.startswith("RESULT ")
    ]
    return dict(**stats, **row)


def cycles(job, dest):
    job = dict(job, out=str(dest.resolve()))
    dest.mkdir(parents=True, exist_ok=False)
    cmd = [
        BLENDER,
        "-b",
        "--factory-startup",
        "-Y",
        "-t",
        "6",
        "--python-exit-code",
        "1",
        "-P",
        "bench/huge/transport_blender.py",
        "--",
    ]
    # Reopening drops the previous Cycles session before updating materials.
    # A retained session plus an edited copy of the BVH exceeds our 24 GiB guard.
    rows = []
    runs = {}
    for mode in job["modes"]:
        trial = dict(job, modes=[mode])
        rec = call(cmd + [json.dumps(trial)], dest / mode)
        rows.extend(rec.pop("rows"))
        runs[mode] = rec
    (dest / "result.json").write_text(
        json.dumps({"job": job, "rows": rows, "runs": runs}, indent=2)
    )


def variant(spec, job, mode):
    x, y, w, h = job["roi"]
    spec["border"] = [x, y, w, h]
    if job.get("direct_only"):
        if job["probe"] != "medium":
            raise ValueError("volume control requires a medium probe")
        spec["camera"][7][1] = 0
    seen = set()
    if mode == "original":
        return
    for m in spec["materials"]:
        g = m["node_graph"]
        for kind, _, sockets in g["leaves"]:
            if job["probe"] == "sss" and kind == 0 and sockets[26]:
                assert g["ops"][0][3][0] == [0] * 4
                sockets[26] = sockets[27] = 0
                seen.add(m["name"])
            elif job["probe"] == "medium" and m["name"] == "Smoke" and kind == 13:
                ops = g["ops"]
                assert ops[0][3][0] == [0] * 4 and ops[sockets[3]][3][0] == [3] * 4
                if mode == "off":
                    sockets[3] = 0
                else:
                    if mode not in ("varying", "absorb", "scatter"):
                        raise ValueError(mode)
                    if mode in ("absorb", "scatter"):
                        # Black absorption input makes sigma_t = density for
                        # either albedo. The difference isolates in-scattering.
                        if ops[sockets[5]][3][0][:3] != [0, 0, 0] or sockets[24]:
                            raise ValueError(
                                "requires black absorption socket and no emission"
                            )
                        if mode == "absorb":
                            sockets[1] = 0
                        else:
                            ops.append(["constant", 0, [], [[0.5, 0.5, 0.5, 1.0]]])
                            sockets[1] = len(ops) - 1
                    (noise,) = [i for i, o in enumerate(ops) if o[0:2] == ["noise", 2]]
                    d = sockets[3]
                    ops.append(["math", 4, [noise, d, d], []])
                    ops.append(["math", 12, [len(ops) - 1, 0, 0], []])
                    sockets[3] = len(ops) - 1
                seen.add(m["name"])
    if sorted(seen) != (job["sss"] if job["probe"] == "sss" else ["Smoke"]):
        raise ValueError("unmatched probe")


def native(src, job, dest):
    exe = (
        Path(os.environ.get("CARGO_TARGET_DIR", "target"))
        / "release/examples/instanced"
    )
    env = dict(
        os.environ, NB_MATERIAL_NODES="1", NB_PACK_IMAGES="1", NB_LARGE_ATLAS="1"
    )
    # The original .blend already supplies both limits. Explicitly honor
    # them in project comparisons regardless of the general product preset.
    env.setdefault("NB_CLAMP_INDIRECT", "1")
    env.pop("NB_INSTANCED_PROFILE", None)
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    for mode in job["modes"]:
        folder = dest / mode
        folder.mkdir()
        for p in src.iterdir():
            if p.suffix in {".bin", ".rgba"}:
                (folder / p.name).hardlink_to(p)
        spec = json.loads((src / "native.json").read_text())
        variant(spec, job, mode)
        (folder / "native.json").write_text(json.dumps(spec))
        for seed in job["seeds"]:
            tag = f"{mode}-{seed}"
            rec = call(
                [str(exe), str(folder.resolve()), str(job["spp"]), str(seed), "1", tag],
                folder / str(seed),
                env,
            )
            assert (
                rec["border"] == job["roi"]
                and [rec["width"], rec["height"]] == job["roi"][2:]
            )
            film = np.fromfile(folder / f"{tag}-0.film", "<f4").reshape(
                rec["height"], rec["width"], 3, 4
            )
            rgb = film[:, :, 0, :3].copy() / job["spp"]
            if not np.isfinite(rgb).all() or rgb.max() <= 0:
                raise ValueError("invalid film")
            rgb.tofile(dest / f"{tag}.rgb")
            rows.append(dict(mode=mode, sha=hashlib.sha256(rgb).hexdigest(), **rec))
    (dest / "result.json").write_text(json.dumps({"job": job, "rows": rows}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=["cycles", "native"])
    p.add_argument("tag")
    p.add_argument("source")
    p.add_argument("cases", nargs="+", choices=BORDERS.keys())
    p.add_argument("--spp", type=int, default=1024)
    p.add_argument(
        "--direct-only",
        action="store_true",
        help="set the volume bounce budget to zero for the smoke control",
    )
    p.add_argument(
        "--components",
        action="store_true",
        help="also render matched black and grey scattering albedos in the varying field",
    )
    args = p.parse_args()
    if (
        not all(re.fullmatch("[a-zA-Z0-9-]+", x) for x in [args.tag, args.source])
        or not 1 <= args.spp <= 4096
    ):
        p.error("check tags or sample count")
    for name in args.cases:
        src, spec, job = description(name, args.source, args.spp)
        if args.components and job["probe"] == "medium":
            job["modes"] += ["absorb", "scatter"]
        if args.direct_only:
            if job["probe"] != "medium":
                p.error("--direct-only is a smoke control")
            job["direct_only"] = True
        dest = ROOT / "borders" / args.tag / name / args.engine
        if args.engine == "cycles":
            cycles(job, dest)
        else:
            native(src, job, dest)

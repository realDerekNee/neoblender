"""Break the GPU sampling switch into stopping and camera free-flight proposals."""

import re, sys
from run12 import *
from stages import win, getref, measure, glints, read8, imgs
from intervals import save, load, welch
import numpy as np
from io import BytesIO
from restore8 import decode
from measure import roi


def compact(d, frame, seed, mode):
    n = np.memmap(d / "film.samples", "<u2", "r", shape=(1080, 1920))
    assert n.min() > 0 and n.max() <= 256
    if "adaptive" not in mode:
        assert n.min() == 256
    b, ref = getref(frame)
    summary = []
    runs = []
    manifest = {}
    name = f"f{frame}-{seed}-{mode}"
    parts = (
        [("raw", "png")]
        if mode.startswith("plain")
        else [("raw", "raw.png"), ("oidn", "oidn.png"), ("final", "png")]
    )
    key = dict(frame=frame, seed=seed, mode=mode)
    archive = folder / "proof"
    for stage, ext in parts:
        k = dict(**key, stage=stage)
        src = d / ("film." + ext)
        data = {}
        f = d / f"film.{stage}.means"
        for line in f.read_text().splitlines():
            region, *rgb = line.split()
            data[region] = np.array(rgb, dtype=float)
        assert data.keys() == win.keys() and np.isfinite(list(data.values())).all()
        a = read8(src)
        summary.extend(measure(a, data, b, ref, n, k))
        if frame == 16:
            runs.extend(glints(a, k))
        dst = imgs / (name + "-" + stage + ".png")
        if dst.exists():
            assert mode == "material" and sha(dst) == sha(src)
        else:
            shutil.move(src, dst)
        manifest[stage] = dict(png=sha(dst), means=sha(f))
    info = next(r for r in (d / "stderr").read_text().splitlines() if "nb: stages history=" in r)
    key.update(
        samples=dict(zip(*[v.tolist() for v in np.unique(n, return_counts=True)])),
        images=manifest,
        history=info,
    )
    save(archive / (name + ".csv"), summary)
    if runs:
        save(archive / (name + "-runs.csv"), runs)
    (archive / (name + ".json")).write_text(json.dumps(key, indent=2) + "\n")
    del n
    (d / "film.samples").unlink()


def group(specs, tag, build="sparse", after=None):
    todo = []
    file = root / "regions"
    file.write_text("".join(" ".join(map(str, [k, *v])) + "\n" for k, v in win.items()))
    for frame, seed, modes in specs:
        s = json.loads((proof / "settings.json").read_text())[str(frame)]["sampling"]
        assert s["samples"] == 256 and not s["use_denoising"] and not s["use_adaptive_sampling"]
        src = scene(frame)
        assert "liquid_guide" not in src.read_text()
        for k in modes:
            assert k in [
                "fixed",
                "adaptive",
                "no-prior",
                "plain-fixed",
                "plain-adaptive",
                *[f"trial{i}" for i in range(5)],
            ]
            options = dict(NB_PROBE_REGIONS=file)
            if k.startswith("trial"):
                assert build == "variants"
                options["NB_PROBE_PROPOSAL"] = int(k[-1])
            if k == "no-prior":
                options["NB_BRANCH_NO_PRIOR"] = 1
            if k.startswith("plain"):
                options.update(NB_PROBE_PLAIN=1, DENOISE=0)
            path = src
            options["NB_ADAPTIVE"] = s["adaptive_threshold"] if k.endswith("adaptive") else "off"
            todo.append((frame, seed, k, path, options))
    jobs = []
    assert 0 < len(todo) <= 11
    with ticket(tag, 140) as run:
        for frame, seed, k, path, options in todo:
            d = launch(
                run,
                f"{tag}-{frame}-{seed}-{k}",
                [[frame, "film", 256, seed]],
                gpu=True,
                build=build,
                source=path,
                **options,
            )
            if k.startswith("trial"):
                assert f"experimental volume proposal {k[-1]}" in (d / "stderr").read_text()
            jobs.append((d, frame, seed, k))
        if after is not None:
            after(run)
    for args in jobs:
        compact(*args)


def gpu_seed(frame, seed, modes, tag):
    group([(frame, seed, modes)], tag)


def reference_stats(frame):
    p = Path("target/vol2/hero") / ("perfume" if frame == 36 else f"v5-perfume-{frame}")
    _, ref = getref(frame)
    meta = [json.loads(s) for s in (p / "timings.jsonl").read_text().splitlines()]
    assert len(meta) == len({m["seed"] for m in meta}) == 8
    values = []
    exists = []
    for i in range(8):
        q = p / f"sample{i:03d}.npy"
        z = q.with_suffix(".npy.v8z")
        a = np.load(q) if q.exists() else np.load(BytesIO(decode(z.read_bytes())))
        exists.append(a[::-1])
        assert meta[i]["samples"] == 256 and meta[i]["i"] == i
        for key, region in win.items():
            v = roi(a[::-1], (0, 0, 1920, 1080), region)
            values.append(
                dict(
                    frame=frame,
                    seed=meta[i]["seed"],
                    region=key,
                    **dict(zip("RGB", v.mean((0, 1), dtype=np.float64))),
                )
            )
    assert np.max(abs(np.mean(exists, axis=0, dtype=float) - ref)) < 1e-4
    return values


if __name__ == "__main__":
    if sys.argv[1] == "refs":
        save(folder / "proof/linear-reference.csv", reference_stats(16) + reference_stats(36))
    else:
        for spec in sys.argv[1:]:
            frame, seed, *modes = spec.split(",")
            gpu_seed(int(frame), int(seed), modes, f"grid-{frame}-{seed}")

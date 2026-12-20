"""Independent paired CPU check of the one-seed scatter2 difference across branches."""

from after9 import base, root, slot, json, no_switches, digest, dump
import numpy as np
import sys

plan = json.loads((root / "volume/plan.json").read_text())
scene = plan["cases"]["scatter2"]
assert sys.argv[1:] in ([], ["--unclamped"])
tag = "cross"
if len(sys.argv) > 1:
    # Diagnostic only. This does not load or modify a product shot.
    scene["cycles"]["sample_clamp_indirect"] = 0.0
    tag = "unclamped"
seeds = [9127 + 6857 * i for i in range(16)]
assert scene["spp"] == 2048 and scene["w"] == 24 and scene["h"] == 16 and scene["seed"] not in seeds
plan["cases"] = {str(s): dict(scene, seed=s) for s in seeds}
path = root / (tag + ".json")
path.write_text(json.dumps(plan))
no_switches()
rows = [dict(seed=s) for s in seeds]
for name, id_ in [("audit", "aa0ea6272bc9"), ("volume", "16c9824e5781")]:
    binary = base / "upstream-r7/.audit" / ("probe-0-" + id_)
    assert binary.with_suffix(".sha").read_text().startswith(id_)
    dest = root / (tag + "-" + name)
    dest.mkdir(exist_ok=True)
    if not (dest / "complete").exists():
        out, _ = slot.dispatch(
            [binary, path, dest, "cpu"],
            dest / "driver.log",
            pristine=True,
            min_disk=4,
            NB_BENCH_MIN_DISK_MIB="2304",
            RAYON_NUM_THREADS="2",
        )
        records = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
        assert len(records) == 16 and all(r["device"] == "cpu" for r in records)
        (dest / "complete").write_text(digest(binary))
    assert (dest / "complete").read_text() == digest(binary)
    for row in rows:
        values = np.fromfile(dest / (str(row["seed"]) + ".f32"), "<f4")
        assert len(values) == 24 * 16 * 3 and np.isfinite(values).all()
        row[name] = float(values.mean(dtype=np.float64))
        for k, v in zip("rgb", values.reshape(-1, 3).mean(0, dtype=np.float64)):
            row[name + "_" + k] = float(v)
dump(root / (tag + ".csv"), rows)
idx = np.random.default_rng(551734).integers(16, size=(20000, 16))
for label in ["", "_r", "_g", "_b"]:
    a, b = [np.array([r[branch + label] for r in rows]) for branch in ("audit", "volume")]
    print(
        label or "rgb",
        a.mean(),
        b.mean(),
        100 * (b.mean() / a.mean() - 1),
        np.quantile(100 * (b[idx].mean(1) / a[idx].mean(1) - 1), [0.025, 0.975]),
    )

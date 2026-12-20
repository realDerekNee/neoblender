"""Stream paired renders through the workspace FIFO and retain only failed images."""
from pathlib import Path
import csv
import hashlib
import json
import os
import shutil
import subprocess as sp
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from prepare import ROOT, WORK, FUZZ, GENERATOR, RENDERER, NAME, draw, sha

sys.path.insert(0, str(FUZZ))
import paired
from cohort import group
from summarize import tags

BIN = WORK / "probe" / NAME
LEASE = ROOT / "bench/physics/gpu_fifo.py"
HERE = Path(__file__).resolve()
PROFILES = {"r6": ("product6", "control6"), "r5": ("product", "control")}
DATA = WORK / "batches"


def check_lease():
    if int(Path(os.environ["NB_BENCH_LOCK"]).read_text()) != os.getppid():
        raise RuntimeError("not a FIFO child")


def signature():
    assert BIN.with_suffix(".sha").read_text().strip() == RENDERER
    return {**{p.name: sha(p) for p in [BIN, HERE, HERE.with_name("prepare.py"),
                                        WORK / "probe/instrument.rs", FUZZ / "scenes.py",
                                        FUZZ / "reference.py", FUZZ / "paired.py",
                                        FUZZ.parent / "physics/accept.py"]},
            "generator": GENERATOR, "renderer": RENDERER, "seeds": list(paired.SEEDS)}


def execute(out, recipes, profile):
    job = paired.prepare(out, recipes, profile=profile)
    extra = paired.flags("metal", profile, 0, False)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_"))}
    env.update(extra)
    dest = out / NAME
    dest.mkdir()
    meta = dict(commit=RENDERER, binary=sha(BIN), device="metal", env=extra)
    (dest / "source.json").write_text(json.dumps(meta))

    def reference(i, plan):
        p = out / f"cpu{i}"
        p.mkdir()
        (p / "plan.json").write_text(json.dumps(plan))
        cmd = ["nice", "-n", "13", paired.BLENDER, "-b", "--factory-startup", "-Y",
               "--python-exit-code", "2", "-P", str(FUZZ / "reference.py"), "--", str(p / "plan.json")]
        with (p / "cycles.log").open("w") as log:
            rc = sp.run(cmd, stdout=log, stderr=sp.STDOUT, env=env).returncode
        if rc:
            raise RuntimeError((p / "cycles.log").read_text()[-1200:])
        actual = json.loads((p / "actual.json").read_text())
        assert actual.keys() == plan["cases"].keys()
        for k in actual:
            (p / (k+".f32")).rename(out / (k+".f32"))
        return actual

    check_lease()
    actual = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        workers = [pool.submit(reference, i, part) for i, part in enumerate(paired.partitions(job, 3))]
        with (dest / "run.log").open("w") as log, (dest / "data.jsonl").open("w") as data:
            rc = sp.run(["nice", "-n", "12", str(BIN), str(out / "plan.json"), str(dest), "metal"],
                        stdout=data, stderr=log, env=env).returncode
        if rc:
            raise RuntimeError((dest / "run.log").read_text()[-1200:])
        for worker in workers:
            result = worker.result()
            assert not actual.keys() & result.keys()
            actual.update(result)
    assert job["cases"].keys() == actual.keys()
    assert len({t["blender"] for t in actual.values()}) == 1
    (out / "actual.json").write_text(json.dumps(actual))
    print(time.strftime("%T"), profile, len(actual), "seed/subframe pairs", flush=True)
    return next(iter(actual.values()))["blender"]


def preview(path, films, k, v):
    # Shared per-scene display transform. Raw statistics never use these previews.
    a, b = [paired.accept.mean_img(film, k).reshape(v["h"], v["w"], 3) for film in films]
    ref = max(a.mean(), b.mean(), 1e-8)
    linear = np.maximum(np.concatenate((b, a, 4 * np.abs(a-b)), 1), 0.) * (0.18 / ref)
    img = Image.fromarray(np.uint8(np.round(255 * (linear / (1.+linear)) ** (1/2.2))))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.resize((384, 128), Image.Resampling.NEAREST).save(path, format="PNG")


def measure(folder, profile, cases, stage):
    product, off = PROFILES[profile]
    start = time.monotonic()
    proof = signature()
    assert shutil.disk_usage(WORK).free > 800_000_000
    with tempfile.TemporaryDirectory(prefix="paired-", dir=WORK) as scratch:
        root = Path(scratch)
        versions = [execute(root / role, cases, role) for role in (product, off)]
        assert versions[0] == versions[1] and proof == signature()
        control, sampled = {}, {}
        paired.collect(root / off, cases, NAME, profile=off, save=False, capture=control)
        scores = paired.collect(root / product, cases, NAME, profile=product,
                                save=False, control=control, capture=sampled)
        rows = []
        for k, v in cases.items():
            score = scores[k]
            decision = group(score)
            assert score["case"] == k
            panel = ""
            if stage == "retry" and decision != "pass":
                panel = f"failed/{profile}/{k}.png"
                preview(DATA / panel, sampled[k], k, v)
            row = dict(case=k, **tags(v), spp=v["spp"], status=decision, image=panel)
            for field in ("delta_pct", "nrmse_pct", "clip_gap_pp", "neo_clip_pct", "cycles_clip_pct",
                          "neo_half_error_pct", "cycles_half_error_pct", "neo", "cycles"):
                row[field] = score.get(field)
            for i, label in enumerate(("neo", "cycles")):
                row[label+"_isolated"] = score["isolated"][i]
                row[label+"_digest"] = hashlib.sha256(b"".join(
                    f[s].tobytes() for f in (sampled[k][i], control[k][i]) for s in sorted(f))).hexdigest()
            rows.append(row)
        files = [p.stat().st_size for p in root.rglob("*") if p.is_file()]
        receipt = dict(signature=proof, blender=versions[0], stage=stage, profile=profile,
                       settings=[paired.settings(t, 0) for t in (product, off)], seconds=time.monotonic()-start,
                       temp_bytes=sum(files), files=len(files), rows=rows)
        folder.parent.mkdir(parents=True, exist_ok=True)
        tmp = folder.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt, allow_nan=False))
        tmp.replace(folder)
        print(folder, Counter(r["status"] for r in rows), "bytes", sum(files), flush=True)


def restored(cases, profile, stage):
    result = {}
    for p in sorted((DATA / profile / stage).glob("*.json")):
        batch = json.loads(p.read_text())
        assert batch["signature"] == signature() and batch["stage"] == stage and batch["profile"] == profile
        for row in batch["rows"]:
            k = row["case"]
            assert k in cases and k not in result
            if row["image"]:
                assert (DATA / row["image"]).exists()
            result[k] = row
    return result


def run(profiles, size):
    base = draw()
    for stage in ("screen", "retry"):
        for profile in profiles:
            todo = base
            if stage == "retry":
                low = restored(base, profile, "screen")
                assert low.keys() == base.keys()
                todo = {k: dict(v, spp=1024) for k, v in base.items() if low[k]["status"] != "pass"}
            done = restored(todo, profile, stage)
            keys = [k for k in todo if k not in done]
            print(stage, profile, "pending", len(keys), flush=True)
            for i in range(0, len(keys), size):
                part = keys[i:i+size]
                cmd = [sys.executable, str(LEASE), sys.executable, str(HERE), "child", profile, stage, *part]
                sp.run(cmd, check=True)
            assert restored(todo, profile, stage).keys() == todo.keys()


if __name__ == "__main__":
    if sys.argv[1] == "child":
        check_lease()
        mode, phase, *names = sys.argv[2:]
        drawset = draw()
        subset = {k: dict(drawset[k], spp=64 if phase == "screen" else 1024) for k in names}
        measure(DATA / mode / phase / (names[0]+".json"), mode, subset, phase)
    else:
        run(sys.argv[2:] or ("r6", "r5"), int(sys.argv[1]))

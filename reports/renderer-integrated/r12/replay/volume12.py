"""The fixed phone in fog, F036. Two disjoint Cycles halves and the volume line's original estimators."""

import json
import os
import shutil
import subprocess as sp
import sys
import time

sys.path.insert(0,"bench/integrated")
from locked import LOCK,REPORT, ROOT, locked
from stills import BLENDER, digest
from scene_profile import flag, from_file, require_effective
from summary import volume_passes

V2 = ROOT / "bench/volume/v2"
sys.path.insert(0, str(V2))
from products import shot
from score import metrics, pixels

dest = REPORT / "integrated" / sys.argv[1] / "volume"
dest.mkdir(exist_ok=True, parents=True)
ref = ROOT / "target/vol2/hero" / ("phone-" + dest.parent.name)
ref.mkdir(exist_ok=True, parents=True)
binpath = ROOT / "target/intbin12"
source = shot("phone", 35 / 59)
scene = dest / "035.nb"
if scene.exists() and scene.read_text() != source:
    raise ValueError("scene changed")
scene.write_text(source)
ir = sp.check_output([binpath / "volume_ir", scene])
if (ref / "scene.json").exists() and (ref / "scene.json").read_bytes() != ir:
    raise ValueError("IR changed, regenerate references in a clean directory")
(ref / "scene.json").write_bytes(ir)


def render(args, log, **extra):
    env = dict(
        os.environ,
        NB_RENDER_CORE="1",
        NB_PHYSICS_REFERENCE="0",
        NB_VOLUME_PROFILE="scene",
        INTEGRATED_VOLUME_SETTINGS=str(dest.parent / "volume-controls.json"),
        NB_WAVEFRONT="0",
        NB_ADAPTIVE="0",
        NB_DENOISER="quality",
        BENCH_REQUIRE_GPU="1",
        RAYON_NUM_THREADS="4",
        DENOISE="1",
    )
    env.update(extra)
    assert not log.exists() and "NB_CLAMP_INDIRECT" not in env and "NB_PHYSICS_UNCLAMPED" not in env
    job = locked(list(map(str, args)), capture_output=True, text=True, env=env)
    log.write_text(job.stdout + job.stderr)
    job.check_returncode()
    if str(args[0]) != BLENDER:
        require_effective(job.stderr, from_file(dest.parent, "volume"))
    return job.stdout


def run():
    warm = dest / "000.nb"
    warm.write_text(shot("phone", 0))
    txt = render(
        [binpath / "volume_frames", 1920, 640, warm, scene],
        dest / "native.log",
        NB_ADAPTIVE="0.01",
        NB_CORE_FOCUS="80",
        NB_SCENE_TRANSPORT=flag(from_file(dest.parent, "volume")),
        NB_CORE_PACK="1",
        NB_DEBUG="1",
    )
    row = next(s.split() for s in txt.splitlines() if s.startswith(str(scene.with_suffix(".png"))))
    assert row[1:3] == ["metal", "oidn-quality-metal"], row
    (dest / "native.json").write_text(
        json.dumps(
            {
                "NB_PHYSICS_REFERENCE": 0, "NB_WAVEFRONT": 0, "head": (dest.parent/"revision.txt").read_text().strip(),
                "NB_SCENE_TRANSPORT": flag(from_file(dest.parent, "volume")),
                "trace_ms": float(row[3]),
                "denoise_ms": float(row[4]),
                "ms": float(row[6]),
                "scene_sha256": digest(scene),
                "exe_sha256": digest(binpath / "volume_frames"),
                "ir_sha256": digest(ref / "scene.json"),
            },
            indent=2,
        )
    )
    print(row, flush=True)


def reference():
    table = ref / "timings.jsonl"
    head = (dest.parent / "revision.txt").read_text().strip()
    receipt = ref / "inputs.json"
    identity = {"head": head, "ir": digest(ref / "scene.json"),
                "cycles_script": digest(V2 / "ref_blender.py"), "profile": "scene"}
    if receipt.exists():
        if json.loads(receipt.read_text()) != identity:
            raise ValueError("volume reference inputs changed")
    elif table.exists():
        raise ValueError("volume timing without a source receipt")
    else:
        receipt.write_text(json.dumps(identity, indent=2))
    rows = [json.loads(s) for s in table.read_text().splitlines()] if table.exists() else []
    for i in range(int(os.environ.get("INTEGRATED_VOLUME_PARTS", "8"))):
        if len(rows) > i:
            assert rows[i]["i"] == i and rows[i]["samples"] == 256 and (ref / f"sample{i:03}.npy").is_file()
            continue
        if min(LOCK.stat().st_mtime+549,float(os.environ["INTEGRATED_STOP_AT"])-8)-time.time()<65:raise SystemExit(74)
        txt = render(
            [
                BLENDER,
                "-b",
                "--factory-startup",
                "-Y",
                "-t",
                4,
                "--python-exit-code",
                1,
                "--python",
                V2 / "ref_blender.py",
                "--",
                ref / "scene.json",
                ref,
                1920,
                256,
                i,
                8,
            ],
            ref / f"cy-{i}.log",
        )
        r = next(json.loads(x[7:]) for x in txt.splitlines() if x.startswith("V2JSON "))
        assert r["net"] > 0 and len(r["device"])==1 and "Apple M4 Pro" in r["device"][0] and r["view"] == "AgX"
        assert r["bounces"]==0 and r["samples"]==256 and r["i"]==i and r["seed"]==117+i*7919
        assert "VOLUME_PROFILE "+flag(from_file(dest.parent,"volume")) in txt
        r.update(linear_sha256=digest(ref/f"sample{i:03}.npy"),head=head,profile="scene",transport=flag(from_file(dest.parent,"volume")))
        with table.open("a") as f:
            print(json.dumps(r), file=f)
        print(i, r["net"], flush=True)
        time.sleep(2)
    if int(os.environ.get("INTEGRATED_VOLUME_PARTS", "8")) < 8:
        return
    sp.run(
        ["/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13", V2 / "split.py", ref.name],
        check=True,
    )
    for f in ("inputs.json", "reference-2048.png", "reference-1024.png", "holdout.png", "timings.jsonl"):
        shutil.copy2(ref / f, dest / f)


def score():
    rows = [json.loads(x) for x in (dest / "timings.jsonl").read_text().splitlines()]
    assert len(rows) == len({r["seed"] for r in rows}) == 8
    assert all(r["linear_sha256"]==digest(ref/f"sample{i:03}.npy") and r["transport"]==flag(from_file(dest.parent,"volume")) and r["head"]==(dest.parent/"revision.txt").read_text().strip() for i,r in enumerate(rows))
    p = scene.with_suffix(".png")
    a, b = dest / "reference-1024.png", dest / "holdout.png"

    def pair(x, y):
        return metrics(pixels(x), pixels(y))

    q = [pair(p, a), pair(b, a), pair(p, b), pair(a, b)]
    seconds = [sum(r["net"] for r in part) for part in [rows[:4], rows[4:]]]
    data = {
        "seconds": seconds,
        "controls2048": [pair(im, dest / "reference-2048.png") for im in (a, b)],
        "vs2048": pair(p, dest / "reference-2048.png"),
        "NB_A": q[0],
        "B_A": q[1],
        "NB_B": q[2],
        "A_B": q[3],
    }
    data["ok"] = volume_passes(data)
    (dest / "score.json").write_text(json.dumps(data, indent=2))
    print(data)


for mode in sys.argv[2:]:
    {"native": run, "reference": reference, "score": score}[mode]()

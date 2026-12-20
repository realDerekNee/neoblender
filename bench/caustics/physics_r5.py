"""Local R5 replay. Use the frozen audit's input validator and linear scorer; no speed ranking."""

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STAGE = REPO / "target/caustics-r5"
AUDIT = STAGE / "bench/physics"
BIN = STAGE / ".audit"
GLASS = (REPO / "../../neoblender-renderer/caustics/glass").resolve()
OUT = GLASS / "r5"
DRAW = "454a9f94b9301c6c81a9065ca85b23f3c53291d2dd29d47a192ecbd6cf06802d"
SUITE = "6a955c57af7f527447c55d645ec4878a72719962"
SOURCES = {
    "ported": ("physics_probe", "40404a8a63ea41239d7d99a7baff914d90ae9fcb"),
    "before": ("physics_before", "52c85a125318af42b2046fedf7844cf9cc6839f7"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
    if read(path) != json.loads(json.dumps(data)):
        raise ValueError(f"Existing evidence differs: {path}")


def suite(*, captured=False):
    # Audit run.py imports its own build and changes cwd. Keep this out of the render process.
    STAGE.mkdir(parents=True, exist_ok=True)
    if not AUDIT.exists():
        ar = subprocess.check_output(["git", "-C", REPO, "archive", SUITE, "bench/physics"])
        subprocess.run(["tar", "-xf", "-", "-C", STAGE], input=ar, check=True)
    sys.path.insert(0, str(AUDIT))
    from panel_replay import protocol

    src = OUT if captured else STAGE / "sealed"
    if not captured and (src / "draw.sha").read_text().strip() != DRAW:
        raise ValueError("Requires the original R5 draw")
    p, pack = protocol(src / "formal", DRAW)
    if len(pack["frames"]["f02"]["lights"]) != 23:
        raise ValueError("Unexpected panel count")
    return p, pack


def prepare():
    p, pack = suite()
    from build import build
    from fixtures import build as fixtures
    from holdout import batch, config
    from profiles import FLAGS, cases, needle_cases, plan

    for f in ("freeze.json", "nonce.json", "scenes.json"):
        put(OUT / "formal" / f, read(STAGE / "sealed/formal" / f))

    records = {}
    for label, (name, revision) in SOURCES.items():
        if not (BIN / name).is_file():
            if build(name, revision=revision, source_repo=REPO) != "native":
                raise ValueError("Expected native transport flags")
        if (BIN / (name + ".sha")).read_text().strip() != revision:
            raise ValueError("Wrong probe revision")
        records[label] = dict(binary=name, revision=revision, draw=DRAW, adapter="native", probe_sha256=sha(BIN / name))
        put(OUT / label / "build.json", records[label])

    jobs = []

    def neo(label, dest, frames, flags):
        rec = records[label]
        path = OUT / dest / rec["binary"]
        inputs = dict(fixtures(), cases=frames)
        if not all(0 < f["spp"] <= 2048 and not f["denoise"] for f in frames.values()):
            raise ValueError("Unexpected sample budget")
        put(path / "inputs.json", inputs)
        settings = dict(NB_RENDER_CORE="1", NB_WAVEFRONT="1")
        for token in flags.split():
            key, value = token.split("=")
            settings["NB_" + key] = value
        put(path / "settings.json", settings)
        rev = path / "revision.txt"
        if not rev.exists():
            rev.write_text(rec["revision"] + "\n")
        jobs.append(dict(path=str(path.relative_to(OUT)), probe=label))

    name = records["ported"]["binary"]
    uniform = OUT / "uniform"
    put(uniform / "record.json", dict(records["ported"], profiles=["physics", "product"], dark=False, mirror=True))
    for mode in ("physics", "product", "control"):
        # R3 and R5 use identical CPU Cycles plans. accept.report validates the plan and actual settings again.
        old = GLASS / "physics/5096a7a/uniform/cycles" / mode
        if read(old / "plan.json") != json.loads(json.dumps(plan(mode))):
            raise ValueError("Incompatible Cycles baseline")
        for src in [old / "actual.json", old / "plan.json", *old.glob("*.f32")]:
            dst = uniform / "cycles" / mode / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copyfile(src, dst)
            if sha(dst) != sha(src):
                raise ValueError("Changed reference")
        neo("ported", Path("uniform") / name / mode, cases(), FLAGS[mode])
    for on in (0, 1):
        neo("ported", Path("uniform") / name / f"lamp-{on}", needle_cases(),
            f"CAUSTICS_SHARP=1 CAUSTICS_DELTA=1 CAUSTICS_MIRROR={on}")

    for mode, group in (("product", "target"), ("control", "off")):
        for label in records:
            neo(label, Path(label) / mode, batch(pack, p, group, ["f02"]), FLAGS[mode])
    for group in ("reference", "target", "off"):
        path = OUT / "formal/renders/f02" / group
        if group != "reference":
            path /= "cycles"
        put(path / "plan.json", config(p, group, batch(pack, p, group, ["f02"])))
        jobs.append(dict(path=str(path.relative_to(OUT))))
    put(OUT / "jobs.json", dict(jobs=jobs, suite=SUITE, draw=DRAW, records=records))
    print("R5", len(jobs), "sequential jobs", pack["seeds"], flush=True)


def capture(worker, log, args, **settings):
    """Unranked audit only. Require the real FIFO lease, not an otherwise idle desktop."""
    import run

    quiet = run.quiet
    args = [str(x) for x in args]
    if not (args[0] == run.blender or args[0] in {str(BIN / n) for n, _ in SOURCES.values()}):
        raise ValueError("Unknown capture program")
    if any(not k.startswith(("NB_CAUSTICS_", "NB_PHYSICS_")) and k not in ("NB_RENDER_CORE", "NB_WAVEFRONT")
           for k in settings):
        raise ValueError("Unexpected transport settings")
    env = dict(os.environ, RAYON_NUM_THREADS="5", BENCH_REQUIRE_GPU="1", BENCH_DEVICE="gpu",
               NB_BENCH_STOP_ON_RESET="1", TMPDIR=str(run.work), **settings)
    kind = worker.before(args)  # Uses the same admission, FIFO and prediction as timed jobs.
    started = time.monotonic()
    deadline = worker.started + 295
    with quiet.lease() as holder, log.open("a") as stream:
        print("clear / GPU queue + PID", os.getpid(), time.strftime("%FT%T"), file=stream, flush=True)
        with quiet.render_job(args, env) as child:
            while True:
                try:
                    data, err = child.communicate(timeout=0.45)
                except subprocess.TimeoutExpired as exc:
                    diagnostics = (exc.stderr or b"").decode(errors="replace")
                    if not (quiet.discard_reason(diagnostics) or time.monotonic() >= deadline
                            or not quiet.owns(holder)):
                        continue
                    data, err = quiet.stop_child(child)
                    stream.write(err + data)
                    raise RuntimeError(f"Stopped capture on error, lost lease or timeout: {log}")
                stream.write(err + data)
                if child.returncode or quiet.discard_reason(err) or not quiet.owns(holder):
                    raise RuntimeError(f"Failed Metal capture: {log}")
                break
    now = time.monotonic()
    worker.high[kind] = max(worker.high.get(kind, 0), 1.3 * (now - started))
    if now - worker.started >= 280:
        worker.release()
    return data.splitlines()


def render():
    import run

    if Path.cwd() != REPO or any(k.startswith(("NB_", "HB_")) for k in os.environ):
        raise ValueError("Run at checkout root without renderer overrides")
    manifest = read(OUT / "jobs.json")
    if manifest["suite"] != SUITE or manifest["draw"] != DRAW:
        raise ValueError("Wrong suite or draw")
    if sha(AUDIT / "paired_cycles.py") != read(OUT / "formal/freeze.json")["suite"]["paired_cycles.py"]:
        raise ValueError("Cycles script changed")
    with run.serial_worker() as worker:
        for job in manifest["jobs"]:
            folder = OUT / job["path"]
            if not folder.resolve().is_relative_to(OUT):
                raise ValueError("Bad job path")
            print(job["path"], flush=True)
            if "probe" in job:
                rec = manifest["records"][job["probe"]]
                name, revision = SOURCES[job["probe"]]
                binary = BIN / name
                if rec["revision"] != revision or sha(binary) != rec["probe_sha256"]:
                    raise ValueError("Probe changed")
                if (folder / "data.jsonl").exists():
                    continue
                lines = capture(worker, folder / "run.log", [binary, folder / "inputs.json", folder, "metal"],
                                **read(folder / "settings.json"))
                rows = [json.loads(r) for r in lines if r.startswith("{")]
                if not rows or any(r.get("device", "metal") != "metal" for r in rows):
                    raise RuntimeError("Incomplete Metal result")
                (folder / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            else:
                if (folder / "actual.json").exists():
                    continue
                log = folder / "blender.log"
                capture(worker, log, [run.blender, "--background", "--factory-startup", "--python-exit-code", "2",
                                  "--python", AUDIT / "paired_cycles.py", "--", folder / "plan.json",
                                  "--cycles-device", "METAL"])
                if re.search(r"falling back to CPU|command buffer.*error|out of memory|Metal.*failed",
                             run.trial_diagnostics(log), re.I):
                    raise RuntimeError(f"Invalid Metal capture in {log}")


def qualified(folder, replay):
    """Test only the requested gates. Other modes and the old program are controls."""
    with (folder / "summary.csv").open() as f:
        (physical,) = (r for r in csv.DictReader(f) if r["profile"] == "physics")
    return (
        physical["common"] == "45"
        and physical["stress"] == "6"
        and physical["lamp_passed"] == "True"
        and replay["passed"]
        and len(replay["rows"]) == 3
        and replay["speedup"] is None
    )


def score():
    suite(captured=True)
    from accept import report
    from panel_replay import score as replay

    uniform = OUT / "uniform"
    record = read(uniform / "record.json")
    manifest = read(OUT / "jobs.json")
    report(uniform, record)
    results = {}
    for label, (name, revision) in SOURCES.items():
        dst = OUT / label
        build = read(dst / "build.json")
        if build != manifest["records"][label] or (build["binary"], build["revision"]) != (name, revision):
            raise ValueError("Wrong source for replay")
        if label == "ported" and any(record[k] != v for k, v in build.items()):
            raise ValueError("Uniform and panel probes differ")
        result = replay(OUT / "formal", dst, DRAW, build)
        results[label] = result
        put(dst / "replay.json", result)
        print(label, result["passed"], [(r["seed"], round(100*r["excess"], 5), r["neo"]["failed"])
                                        for r in result["rows"]])

    if not qualified(uniform / record["binary"], results["ported"]):
        raise SystemExit("R5 regression did not pass all requested checks")


if __name__ == "__main__":
    {"prepare": prepare, "render": render, "score": score}[sys.argv[1]]()

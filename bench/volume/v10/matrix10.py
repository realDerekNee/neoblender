"""Pin R8 audit, isolate artifacts, run the two defaults and the unclamped control."""

from pathlib import Path
import sys, os, shlex, hashlib, shutil, json, subprocess as sp

repo = Path.cwd()
here = Path(__file__).resolve().parent
base = repo / "target/vol10"
src = base / "upstream-r8"
audit = src / "bench/physics"
ref = "b1ff966b73"


def git(*args):
    return sp.check_output(["git", *args])


sha = git("rev-parse", sys.argv[1] + "^{commit}").decode().strip()
dest = base / ("accept-" + sha[:12])
dest.mkdir(exist_ok=True)
if not audit.exists():
    src.mkdir(exist_ok=True)
    sp.run(["tar", "xf", "-", "-C", str(src)], input=git("archive", ref, "bench/physics"), check=True)
for path in audit.glob("*.py"):
    raw = git("show", ref + ":bench/physics/" + path.name)
    if path.name == "build.py":
        raw = raw.replace(b"'-j','5'", b"'-j','2'")
        path.write_bytes(raw)
    assert raw == path.read_bytes()
(audit / "lock.sh").write_text(
    "#!/bin/sh\nexec " + shlex.join([sys.executable, str(here / "matrixguard10.py")]) + ' "$@"\n'
)
os.environ["NB_BENCH_LOCK"] = str((repo / "../../.gpu-bench.lock").resolve())
os.environ.pop("DENOISE", None)
sys.path.insert(0, str(audit))
import accept
from profiles import cases, FLAGS, plan
from port_check import check

name = "probe-0-" + sha[:12]
manifest = dest / "manifest.json"
if not manifest.exists():
    rec = dict(binary=name, ref=sha, revision=sha, profiles=["physics", "product"], dark=False, mirror=False)
    rec["adapter"] = accept.compile_probe(name, revision=sha, source_repo=repo)
    rec["probe_sha256"] = hashlib.sha256((accept.work / name).read_bytes()).hexdigest()
    manifest.write_text(json.dumps([rec], indent=2))
(rec,) = json.loads(manifest.read_text())
assert rec["adapter"] == "native-r7" and rec["revision"] == sha
assert rec["probe_sha256"] == hashlib.sha256((accept.work / name).read_bytes()).hexdigest()


def native(mode):
    group = dest / name / mode
    if not (group / "complete").exists():
        print("Neo", mode, flush=True)
        accept.run(name, str(group), settings=FLAGS[mode], custom=cases())
        (group / "complete").write_text(sha)
    assert (group / "complete").read_text() == sha


def cycles(mode):
    dst = dest / "cycles" / mode
    # Only reuse complete CPU reference files when the immutable input matches,
    # including all authored settings and cases.
    prev = repo / "target/vol9/accept-16c9824e5781/cycles" / mode
    if not dst.exists() and (prev / "actual.json").is_file():
        job = json.loads((prev / "plan.json").read_text())
        assert job == json.loads(json.dumps(plan(mode)))
        assert set(json.loads((prev / "actual.json").read_text())) == set(job["cases"])
        for name, case in job["cases"].items():
            assert (prev / (name + ".f32")).stat().st_size == case["w"] * case["h"] * 12
            assert all(x["material"].get("alpha", 1) != 0 for x in case["objects"].values())
        shutil.copytree(prev, dst)
    if not (dst / "actual.json").is_file():
        print("Cycles", mode, flush=True)
        accept.cycles(mode, dst, "/Applications/Blender.app/Contents/MacOS/Blender")
    assert json.loads((dst / "plan.json").read_text()) == json.loads(json.dumps(plan(mode)))


if "--compile" in sys.argv:
    print(rec)
    sys.exit(0)
native("physics")
cycles("physics")
accept.report(dest, dict(rec, profiles=["physics"]))
if "--physics-only" not in sys.argv:
    for mode in ("product", "control"):
        native(mode)
        cycles(mode)
    if not check(dest, rec):
        raise SystemExit(1)

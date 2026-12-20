"""Re-run the common audit at an exact Git revision. No changes to its metrics or scenes."""

from pathlib import Path
import os, sys, subprocess, shlex, hashlib, json, shutil
from lease import local_slot

here = Path(__file__).resolve().parent
repo = Path.cwd()
base = repo / "target/vol7"
archive = base / "upstream"
audit = archive / "bench/physics"
sha = subprocess.check_output(["git", "rev-parse", sys.argv[1] + "^{commit}"], text=True).strip()
dest = base / ("accept-" + sha[:12])
auditref = "6a955c5"
if not audit.exists():
    archive.mkdir(parents=True, exist_ok=True)
    data = subprocess.check_output(["git", "archive", auditref, "bench/physics"])
    subprocess.run(["tar", "xf", "-", "-C", str(archive)], check=True, input=data)
for f in audit.glob("*.py"):
    raw = subprocess.check_output(["git", "show", auditref + ":bench/physics/" + f.name])
    if f.name == "build.py":
        raw = raw.replace(b"'-j','5'", b"'-j','2'")
        f.write_bytes(raw)
    assert raw == f.read_bytes()
(audit / "lock.sh").write_text(
    "#!/bin/sh\nexec " + shlex.join([sys.executable, str(here / "matrix_guard.py")]) + ' "$@"\n'
)
os.environ["NB_BENCH_LOCK"] = str((repo / "../../.gpu-bench.lock").resolve())
os.environ.pop("DENOISE", None)
sys.path.insert(0, str(audit))
import accept
from profiles import plan, cases, FLAGS, dark_cases, PILOT
from port_check import check

outname = "probe-0-" + sha[:12]
rec = dict(
    binary=outname,
    ref=sha,
    revision=sha,
    profiles=["physics", "product"],
    dark=True,
    dark_denoiser="oidn-quality-metal",
    mirror=False,
)
manifest = dest / "manifest.json"
dest.mkdir(exist_ok=True)
# No Cycles setting or fixture changed between the two audit heads.
# Reuse only the paired Cycles side from the same Mac. Always trace native again.
previous = repo / "target/vol5/accept-f0ec8a3a704e/cycles"
if previous.exists() and not (dest / "cycles").exists():
    files = [
        "accept.py",
        "paired_cycles.py",
        "profiles.py",
        "fixtures.py",
        "cycles.py",
        "score.py",
        "port_check.py",
    ]
    subprocess.run(
        ["git", "diff", "--exit-code", "90dd5dd", auditref, "--", *["bench/physics/" + f for f in files]],
        check=True,
    )
    shutil.copytree(previous, dest / "cycles")
    for item in previous.rglob("*"):
        if item.is_file():
            assert item.read_bytes() == (dest / "cycles" / item.relative_to(previous)).read_bytes()
    print("Reused unchanged Cycles controls from 90dd5dd", flush=True)
if manifest.exists():
    rec = json.loads(manifest.read_text())[0]
    assert rec["revision"] == sha
for mode in ["physics", "product", "control"]:
    folder = dest / "cycles" / mode
    if not (folder / "actual.json").is_file():
        print("Cycles", mode, flush=True)
        accept.cycles(mode, folder, "/Applications/Blender.app/Contents/MacOS/Blender")
if "adapter" not in rec:
    os.chdir(repo)
    with local_slot():
        os.chdir(archive)
        rec["adapter"] = accept.compile_probe(outname, revision=sha, source_repo=repo)
        rec["probe_sha256"] = hashlib.sha256((accept.work / outname).read_bytes()).hexdigest()
        manifest.write_text(json.dumps([rec], indent=2))
assert rec["adapter"] == "native"
assert rec["probe_sha256"] == hashlib.sha256((accept.work / outname).read_bytes()).hexdigest()
only = "--physics-only" in sys.argv
for mode in (["physics"] if only else ["physics", "product", "control", "pilot-raw", "pilot-beauty"]):
    group = dest / outname / mode
    if (group / "complete").is_file():
        continue
    audit_dark = mode.startswith("pilot-")
    accept.run(
        outname,
        str(group),
        settings=PILOT if audit_dark else FLAGS[mode],
        custom=dark_cases() if audit_dark else cases(),
        denoise=mode == "pilot-beauty",
    )
    (group / "complete").write_text(sha)
if only:
    focused = dest / "first-score"
    for key in ("cycles/physics", outname + "/physics"):
        source = dest / key
        if not (focused / key).exists():
            shutil.copytree(source, focused / key)
        for f in source.rglob("*"):
            if f.is_file():
                assert (focused / f.relative_to(dest)).read_bytes() == f.read_bytes()
    ok = accept.report(focused, dict(rec, profiles=["physics"], dark=False))
    print("All requested rows and the separate image gates are in summary.csv.")
    raise SystemExit(0 if ok else 1)
print("Aggregate and port regression follow. A preset failure remains a failure.")
passed = check(dest, rec)
if not passed:
    raise SystemExit(1)

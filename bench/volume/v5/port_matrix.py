"""Re-run the common audit at an exact Git revision. No changes to its metrics or scenes."""

from pathlib import Path
import os, sys, subprocess, shlex, hashlib, json
from lease import local_slot

here = Path(__file__).resolve().parent
repo = Path.cwd()
base = repo / "target/vol5"
archive = base / "upstream"
audit = archive / "bench/physics"
sha = subprocess.check_output(["git", "rev-parse", sys.argv[1] + "^{commit}"], text=True).strip()
dest = base / ("accept-" + sha[:12])
auditref = "90dd5dd"
if not audit.exists():
    archive.mkdir(parents=True)
    data = subprocess.check_output(["git", "archive", auditref, "bench/physics"])
    subprocess.run(["tar", "xf", "-", "-C", str(archive)], check=True, input=data)
for f in audit.glob("*.py"):
    raw = subprocess.check_output(["git", "show", auditref + ":bench/physics/" + f.name])
    if f.name == "build.py":
        raw = raw.replace(b"'-j','5'", b"'-j','2'")
        f.write_bytes(raw)
    assert raw == f.read_bytes()
(audit / "lock.sh").write_text(
    "#!/bin/sh\nexec " + shlex.join([sys.executable, str(here / "audit_guard.py")]) + ' "$@"\n'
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
for mode in ["physics", "product", "control", "pilot-raw", "pilot-beauty"]:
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
print("Aggregate and port regression follow. A preset failure remains a failure.")
passed = check(dest, rec)
if not passed:
    raise SystemExit(1)

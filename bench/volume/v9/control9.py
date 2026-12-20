"""Check the original unfixed and fixed audit commits without changing this branch."""

from pathlib import Path
from after9 import base, git, root, probe, sp, sys, json, digest
import csv

audit = (base / "upstream-r7/bench/physics").resolve()
assert audit.is_dir() and (root / "volume/plan.json").exists()
assert git("rev-parse", "aa0ea62^") == git("rev-parse", "08a0e46")
assert git("diff", "08a0e46", "aa0ea62", "--", "crates/") == git(
    "diff", "cfbb21c", "0a35a01", "--", "crates/"
)
guards = {}
for rev in ("08a0e46", "aa0ea62", "5930565", "16c9824"):
    code = git("show", rev + ":crates/neoblender-render/src/metal_pt.rs").decode()
    guards[rev] = [s.strip() for s in code.splitlines() if "has_transmission || (has_volume && " in s]
assert [len(v) for v in guards.values()] == [0, 0, 3, 3]
data = dict(guards=guards, probes={})
for rev, tag in [("08a0e46", "audit_old"), ("aa0ea62", "audit_fixed")]:
    sha = git("rev-parse", rev).decode().strip()
    name = "probe-0-" + sha[:12]
    exe = base / "upstream-r7/.audit" / name
    if not exe.is_file():
        cmd = """from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
repo=Path.cwd()
from build import build
assert build(sys.argv[2],revision=sys.argv[3],source_repo=repo)=="native-r7"
"""
        sp.run([sys.executable, "-c", cmd, audit, name, sha], check=True)
    data["probes"][tag] = dict(sha=sha, binary=digest(exe))
    if not (root / "volume" / tag / "log").exists():
        probe(sha[:12], "volume", "metal", tag, dict(NB_RENDER_CORE="1", NB_WAVEFRONT="1"))
(root / "negative-control.json").write_text(json.dumps(data, indent=2) + "\n")
result = sp.check_output(
    [
        sys.executable,
        audit / "r7/volume.py",
        root / "volume",
        "audit_old",
        "audit_fixed",
        "partial",
        "cpu",
        "fused",
        "complete",
    ],
    text=True,
)
print(result)
rows = list(csv.DictReader(result.splitlines()))
assert abs(float(rows[-1]["audit_old"]) - float(rows[-1]["audit_fixed"])) > 0.01
assert abs(float(rows[0]["audit_old"]) - float(rows[0]["audit_fixed"])) < 1e-5
for r in rows:
    assert max(abs(float(r[label]) - float(r["cpu"])) for label in ["partial", "complete", "fused"]) < 1e-5
(root / "negative-control.csv").write_text(result)

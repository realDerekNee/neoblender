"""Score only completed profiles with the unmodified R3 evaluator. No new renders."""

from pathlib import Path
import json, re, shutil, sys, subprocess, csv

base = Path("target/vol5").resolve()
here = base / "upstream/bench/physics"
out = Path(sys.argv[1]).resolve() / "r3"
out.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(here))
for f in ("accept.py", "profiles.py", "fixtures.py", "score.py", "port_check.py"):
    assert (here / f).read_bytes() == subprocess.check_output(["git", "show", "90dd5dd:bench/physics/" + f])
import accept

root = base / "accept-f0ec8a3a704e"
(rec,) = json.loads((root / "manifest.json").read_text())
name = rec["binary"]
assert rec["revision"].startswith("f0ec8a3") and rec["adapter"] == "native"
done = {
    k.name
    for k in (root / name).iterdir()
    if k.is_dir() and (k / "complete").exists() and (k / "complete").read_text() == rec["revision"]
}
assert "physics" in done
profiles = ["physics"]
if {"product", "control"} <= done:
    profiles.append("product")
dark = {"pilot-raw", "pilot-beauty"} <= done
selected = dict(rec, profiles=profiles, dark=dark)
snap = base / "scored" / ("-".join(sorted(done)))
(snap / name).mkdir(parents=True, exist_ok=True)
for item in [Path("cycles"), *[Path(name) / k for k in done]]:
    link = snap / item
    if not link.exists():
        link.symlink_to(root / item, target_is_directory=True)
    assert link.resolve() == (root / item).resolve()
accept.report(snap, selected)
for f in (snap / name).glob("*.csv"):
    shutil.copy2(f, out / f.name)
(out / "scope.json").write_text(
    json.dumps(dict(selected, audit_commit="90dd5dd", completed=sorted(done)), indent=2) + "\n"
)
with (out / "native.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["commit", "suite", "passed", "failed", "ignored", "filtered"])
    for folder, rev, labels in [
        ("port-tests", "f0ec8a3", ["all", "physics", "mean"]),
        ("port-film", "3d6d358", ["all", "physics", "mean", "cpu", "wf", "fused"]),
    ]:
        assert (
            (base / folder / ("revision.txt" if folder == "port-tests" else "revision"))
            .read_text()
            .startswith(rev)
        )
        for label in labels:
            lines = (base / folder / (label + ".log")).read_text()
            matches = re.findall(
                r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored; 0 measured; (\d+) filtered out",
                lines,
            )
            (data,) = matches
            assert data[1] == "0"
            w.writerow([rev, label, *data])
print("Completed", sorted(done), "scored", profiles, "dark", dark)

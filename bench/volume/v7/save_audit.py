"""Export original native audit scores, code provenance, and the control identities."""

from pathlib import Path
import csv, json, sys, shutil, hashlib, subprocess
from slot import base
from evidence import table


def export(ref, out):
    revision = subprocess.check_output(["git", "rev-parse", ref], text=True).strip()
    d = base / ("accept-" + revision[:12])
    (record,) = json.loads((d / "manifest.json").read_text())
    assert record["revision"] == revision
    only = "--physics-only" in sys.argv
    group = (d / "first-score" if only else d) / record["binary"]
    out.mkdir(exist_ok=True, parents=True)
    for mode in (("physics",) if only else ("physics", "product", "control", "pilot-raw", "pilot-beauty")):
        assert (group / mode / "complete").read_text() == revision
    for file in group.glob("*.csv"):
        shutil.copyfile(file, out / file.name)
    if only:
        record.update(profiles=["physics"], dark=False)
    (out / "manifest.json").write_text(json.dumps([record], indent=2))
    controls = []
    for r in sorted((d / "cycles").rglob("*")):
        if r.is_file():
            controls.append(dict(file=r.relative_to(d), sha256=hashlib.sha256(r.read_bytes()).hexdigest()))
    table(out / "controls.csv", controls)
    port = "d59db3f"
    subprocess.run(
        ["git", "diff", "--exit-code", port, revision, "--", "crates", "bench/physics"], check=True
    )
    table(
        out / "ports.csv",
        [
            dict(source=a, applied=b)
            for a, b in zip(
                ("05ba59a", "e713f35", "0986640", "d59db3f"), ("552b32c", "7ee3651", "da03d98", "7561d54")
            )
        ],
    )
    print((out / "summary.csv").read_text())


if __name__ == "__main__":
    export(sys.argv[1], Path(sys.argv[2]))

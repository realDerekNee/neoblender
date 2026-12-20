"""Run unmodified physics audit R5 probes under a single FIFO lease, never time them."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import metal_batch as mb

TOOL = Path(".audit/tools-r5/bench/physics").resolve()
ROOT = Path.cwd().resolve()
AUDIT = "6a955c57"
CYCLES = "physics-r2/c64f907f1cf2"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(root, action, revision):
    ref = subprocess.check_output(
        ["git", "rev-parse", "--verify", revision + "^{commit}"], text=True
    ).strip()
    name = "probe-0-" + ref[:12]
    d = root / "physics-r5" / ref[:12]
    sys.path.insert(0, str(TOOL))
    import accept as a

    for src in (*TOOL.glob("*.py"), *TOOL.glob("*.rs")):
        assert src.read_bytes() == subprocess.check_output(
            ["git", "-C", ROOT, "show", AUDIT + ":bench/physics/" + src.name]
        )
    binary = a.work / name
    manifest = d / "manifest.json"
    if action == "build":
        assert not d.exists()
        for mode in ("physics", "control", "product"):
            src = root / CYCLES / "cycles" / mode
            assert json.loads((src / "plan.json").read_text()) == json.loads(
                json.dumps(a.plan(mode))
            )
        adapter = a.compile_probe(name, revision=ref, source_repo=ROOT)
        assert adapter == "native"
        shutil.copytree(root / CYCLES / "cycles", d / "cycles")
        rec = {
            "profiles": ["physics", "product"],
            "binary": name,
            "dark": True,
            "dark_denoiser": a.DARK_MODES[0],
            "mirror": False,
            "revision": ref,
            "ref": ref,
            "adapter": adapter,
            "probe_sha256": sha(binary),
        }
        manifest.write_text(json.dumps([rec], indent=2))
        return
    (rec,) = json.loads(manifest.read_text())
    assert sha(binary) == rec["probe_sha256"] and rec["revision"] == ref
    if action == "worker":
        mb.locked()
        assert not (d / name).exists()
        a.execute(
            name,
            d / name,
            ["physics", "product", "control"],
            dark=True,
            parent_lease=True,
        )
        mb.locked()
        return
    if action == "run":
        # build.py changes cwd. Use an absolute worker path and return to the worktree.
        import os

        os.chdir(ROOT)
        sys.argv[0] = str(Path(__file__).resolve())
        mb.batch(d, str(root), "worker", ref)
    elif action != "score":
        raise ValueError(action)
    assert 0 < json.loads((d / "lease.json").read_text())["seconds"] < 600
    a.report(d, rec)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3])

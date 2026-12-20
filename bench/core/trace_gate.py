"""Run unmodified physics audit R5–R8 probes under a single FIFO lease, never time them."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import metal_batch as mb

R8 = "--r8" in sys.argv
R7 = "--r7" in sys.argv or R8
R6 = "--r6" in sys.argv or R7
TOOLS = "tools-r7" if R7 else "tools-r6" if R6 else "tools-r5"
FOLDER = (
    "physics-r8" if R8 else "physics-r7" if R7 else "physics-r6" if R6 else "physics-r5"
)
SWITCH = ["--r8"] if R8 else ["--r7"] if R7 else ["--r6"] if R6 else []
TOOL = Path(".audit", TOOLS, "bench/physics").resolve()
ROOT = Path.cwd().resolve()
# R8 kept the same top-level adapter. Verify every byte against the R8 tree.
AUDIT = "7dedd70a" if R8 else "6f0fa397" if R7 else "8f882a93" if R6 else "6a955c57"
CYCLES = "physics-r2/c64f907f1cf2"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(root, action, revision):
    ref = subprocess.check_output(
        ["git", "rev-parse", "--verify", revision + "^{commit}"], text=True
    ).strip()
    name = "probe-0-" + ref[:12]
    d = root / FOLDER / ref[:12]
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
        adapter = a.compile_probe(name, revision=ref, source_repo=ROOT)
        assert adapter == ("native-r7" if R7 else "native-r6" if R6 else "native")
        for mode in ("physics", "control", "product"):
            src = root / CYCLES / "cycles" / mode
            dst = d / "cycles" / mode
            job = a.plan(mode)
            if json.loads((src / "plan.json").read_text()) == json.loads(
                json.dumps(job)
            ):
                shutil.copytree(src, dst)
            else:
                # R6 changes glossy depth and the transport flags. Run the
                # official CPU Cycles script, never reuse unmatched images.
                assert R6 and not job.get("metal", False)
                dst.mkdir(parents=True)
                path = dst / "plan.json"
                path.write_text(json.dumps(job, indent=2))
                with (dst / "blender.log").open("w") as log:
                    subprocess.run(
                        [
                            mb.BLENDER,
                            "--background",
                            "--factory-startup",
                            "--disable-autoexec",
                            "--python-exit-code",
                            "2",
                            "--python",
                            str(TOOL / "paired_cycles.py"),
                            "--",
                            str(path),
                        ],
                        check=True,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
            actual = json.loads((dst / "actual.json").read_text())
            for key, c in job["cases"].items():
                assert actual[key]["settings"] == (
                    a.settings(job, c)
                    if R7
                    else {
                        **job["cycles"],
                        "seed": c["seed"],
                        "samples": c["spp"],
                    }
                )
                assert (dst / (key + ".f32")).stat().st_size == c["w"] * c["h"] * 12
            print(mode, "Cycles ready", flush=True)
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
        mb.quiet.MAX_JOB_SECONDS = 275
        mb.batch(d, str(root), "worker", ref, *SWITCH)
    elif action != "score":
        raise ValueError(action)
    assert 0 < json.loads((d / "lease.json").read_text())["seconds"] < 600
    a.report(d, rec)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3])

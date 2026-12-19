"""Sample a bright and a dim exit after two mirrors, with or without bounded fog."""

from pathlib import Path
import sys, shutil, subprocess, os, re
from lease import run, local_slot
from references import base
from evidence import table

case = base / "profile"
state = Path("crates/neoblender-render/src")


def build(label):
    # Instrument the exact as-picked tree with the same test only.
    dest = case / label
    dest.mkdir(parents=True, exist_ok=True)
    with local_slot():
        if label == "before":
            archive = case / "as-picked"
            archive.mkdir(exist_ok=True)
            items = [
                "Cargo.toml",
                "Cargo.lock",
                "crates",
                "bench/core/dial.nb",
                "bench/core/precision.nb",
                "bench/core/precision_m.nb",
                "bench/scenes/q02_caustics.nb",
            ]
            data = subprocess.check_output(["git", "archive", "f0ec8a3", *items])
            subprocess.run(["tar", "xf", "-", "-C", str(archive)], input=data, check=True)
            rel = state / "pathtracer/infinity_test.rs"
            shutil.copy2(rel, archive / rel)
        else:
            archive = Path.cwd()
        env = dict(os.environ, CARGO_PROFILE_RELEASE_LTO="false", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8")
        if label == "before":
            env["CARGO_TARGET_DIR"] = str((base / "lab/target").resolve())
            for f in ("metal_pt.metal", "pathtracer.rs", "metal_pt.rs"):
                (archive / state / f).touch()
        args = [
            "cargo",
            "test",
            "--offline",
            "--locked",
            "--release",
            "-j",
            "2",
            "-p",
            "neoblender-render",
            "--lib",
            "--no-run",
        ]
        proc = subprocess.run(args, cwd=archive, env=env, stderr=subprocess.PIPE, text=True)
        print(proc.stderr[-900:], flush=True)
        proc.check_returncode()
        binary = archive / re.search(r"Executable unittests .*? \((.+)\)", proc.stderr)[1]
        shutil.copy2(binary, dest / binary.name)
        return dest / binary.name


def execute(label, modes):
    bin = build(label)
    d = bin.parent
    presets = {"physics": (1, 0, 1), "control": (0, 1, 1), "product": (0, 0, 1), "fused": (1, 0, 0)}
    for mode in modes:
        ref, uncapped, wf = presets[mode]
        path = d / (mode + ".log")
        assert not path.exists(), path
        try:
            result = run(
                [
                    bin,
                    "emitter_in_fog_respects_transport_preset",
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ],
                path,
                NB_DUMP_AOV=str(d / mode),
                NB_PHYSICS_REFERENCE=str(ref),
                NB_PHYSICS_UNCLAMPED=str(uncapped),
                NB_WAVEFRONT=str(wf),
                NB_RENDER_CORE=str(wf),
                DENOISE="0",
            )
        except SystemExit:
            result = path.read_text()
            if (
                label != "before"
                or result.count("EMITTER ") != 4
                or "forward emitter brightness does not follow" not in result
            ):
                raise
        else:
            assert label != "before" and "1 passed" in result
        print(mode, *[s for s in result.splitlines() if "EMITTER " in s], flush=True)


def report(out):
    rows = []
    for path in sorted(case.glob("*/*.log")):
        data = path.read_text()
        for item in data.splitlines():
            if "EMITTER " not in item:
                continue
            cpu, fog, low, high, ratio = item.split("EMITTER ")[1].split()
            rows.append(
                dict(
                    version=path.parent.name,
                    mode=path.stem,
                    device="cpu" if cpu == "true" else "metal",
                    fog=fog,
                    low=low,
                    high=high,
                    ratio=ratio,
                )
            )
    table(out / "forward-profile.csv", rows)


if __name__ == "__main__":
    if sys.argv[1] in ("before", "after"):
        execute(sys.argv[1], sys.argv[2:])
    else:
        report(Path(sys.argv[1]))

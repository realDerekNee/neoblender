"""Replay the physics team's frozen probes on a disposable copy of this branch."""

import argparse
import importlib
import io
import json
import os
import shutil
import subprocess as sp
import sys
import tarfile
import zipfile

import numpy as np
from locked import REPORT, ROOT, locked

AUDIT = "23e3a59"
TEMP = ROOT / ".integrate/r10"
PKG = TEMP / "bench/physics"
WORK = TEMP / ".audit"


def prepare():
    TEMP.mkdir(exist_ok=True)
    blob = sp.check_output(["git", "archive", AUDIT, "bench/physics"], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        t.extractall(TEMP, filter="data")
    # The scripts run one directory below the worktree. Anchor the archive
    # command at the git root so the crates tree is never silently empty.
    p = PKG / "build.py"
    p.write_text(
        p.read_text().replace(
            "['git','archive',sha+':crates']", "['git','-C',str(here.parents[3]),'archive',sha+':crates']"
        )
    )
    with zipfile.ZipFile(REPORT / "physics-audit/r1/evidence.zip") as z:
        for seed in (233, 9941):
            z.extract(f".audit/cornell-{seed}.f32", TEMP)
        for seed in (17431, 69061, 91387):
            z.extract(f".audit/sharp/renderer-caustics/port60_{seed}.f32", TEMP)
    sha = sp.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    (PKG / "integrated.txt").write_text(
        "".join(f"origin/explore/{tag} {sha}\n" for tag in ("renderer-core", "video-denoise", "video-10x"))
    )
    sp.run([sys.executable, PKG / "build.py", "candidate"], check=True)
    sp.run(
        [sys.executable, PKG / "video.py", "video-denoise", "video-10x"],
        check=True,
        env=dict(os.environ, PHYS_REFS="integrated.txt"),
    )
    sp.run(
        [
            "cargo",
            "build",
            "--offline",
            "--release",
            "-j",
            "3",
            "-p",
            "neoblender-render",
            "--example",
            "gpu_bench",
            "--example",
            "production",
            "--example",
            "volume_frames",
        ],
        cwd=WORK / "src",
        check=True,
        env=dict(
            os.environ,
            CARGO_PROFILE_RELEASE_LTO="false",
            CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
            CARGO_PROFILE_RELEASE_OPT_LEVEL="2",
            CARGO_TARGET_DIR=str(WORK / "target"),
        ),
    )


def binary(name):
    rev = (WORK / (name + ".sha")).read_text().strip()
    for path in ("crates", "Cargo.toml", "Cargo.lock"):
        if sp.run(["git", "diff", "--quiet", rev, "HEAD", "--", path], cwd=ROOT, check=False).returncode:
            raise RuntimeError("rebuild probes after merging")
    return WORK / name


def primary(dest, gpu, sharp=False, reference=False):
    sys.path.insert(0, str(PKG))
    from fixtures import build
    from score import metrics, save

    device = "metal" if gpu else "cpu"
    suite = device + ("-sharp" if sharp else "-reference" if reference else "")
    path = dest / suite / "candidate"
    path.mkdir(parents=True, exist_ok=True)
    inputs = build()
    (path / "inputs.json").write_text(json.dumps(inputs))
    shutil.copyfile(WORK / "candidate.sha", path / "revision.txt")
    args = [binary("candidate"), path / "inputs.json", path, device]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_"))}
    env.update(RAYON_NUM_THREADS="5")
    if gpu:
        env.update(NB_RENDER_CORE="1", NB_WAVEFRONT="1")
    if reference:
        env.update(NB_PHYSICS_REFERENCE="1")
    if sharp:
        env.update(NB_CAUSTICS_SHARP="1", NB_CAUSTICS_DELTA="1")
    (path / "settings.json").write_text(json.dumps({k: v for k, v in env.items() if k.startswith("NB_")}))
    if gpu:
        job = locked(args, capture_output=True, text=True, env=env)
    else:
        job = sp.run(args, capture_output=True, text=True, env=env, check=False)
    (path / "run.log").write_text(job.stderr)
    job.check_returncode()
    (path / "data.jsonl").write_text(job.stdout)
    rows = metrics(path)
    assert len(rows) == 45 and len(list(path.glob("*.f32"))) == 29
    save(dest / f"{suite}.csv", rows)
    print(suite, sum(x["passed"] for x in rows), "/ 45", flush=True)


def motion(dest):
    rows = []
    for name, radius in [("video-denoise", 16), ("video-10x", 16), ("radius0", 0)]:
        sub = dest / "motion" / name
        sub.mkdir(exist_ok=True, parents=True)
        cmd = binary(("video-10x" if name == "radius0" else name) + "-motion")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_"))}
        env.update(
            NB_PHYSICS_REFERENCE="1",
            PHYS_SPEC=f"{radius},queue1",
            NB_VIDEO_DENOISE="temporal",
            NB_VIDEO_RGB="1",
            NB_ANIM_TRANSPORT_TIMINGS="1",
            NB_ANIM_TRANSPORT_RIGID="1",
        )
        job = locked([cmd, WORK / "motion.json", sub], env=env, capture_output=True, text=True)
        (sub / "log.txt").write_text(job.stdout + job.stderr)
        job.check_returncode()
        if name == "video-denoise":
            sp.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    sub / "candidate.mp4",
                    "-pix_fmt",
                    "rgba",
                    "-f",
                    "rawvideo",
                    sub / "candidate.rgba",
                ],
                check=True,
            )

        def read(tag, sub=sub):
            return np.fromfile(sub / (tag + ".rgba"), "u1").reshape(17, 128, 192, 4)[..., :3].astype(float)

        ref = read("reference")
        base = read("still") - ref
        cand = read("candidate") - ref

        def psnr(e):
            return 20 * np.log10(255 / np.sqrt(np.mean(e * e, axis=(1, 2, 3))))

        def rms(e):
            return float(np.sqrt(np.mean(np.diff(e, axis=0) ** 2)))

        p, q = psnr(base), psnr(cand)
        for i in range(17):
            row = {"mode": name, "frame": i, "still_db": p[i], "candidate_db": q[i], "passed": q[i] >= p[i]}
            for tag, e in (("still", base), ("candidate", cand)):
                row[tag + "_central_mae"] = np.mean(abs(e[i, 32:96, 48:144]))
                mask = np.max(abs(ref[i] - ref[i - 1]), -1) > 16 if i else None
                row[tag + "_moving_mae"] = np.mean(abs(e[i][mask])) if i and mask.any() else ""
                row[tag + "_rms"] = rms(e[i - 1 : i + 1]) if i else ""
            rows.append(row)
        info = {
            "match": int(sum(q >= p)),
            "still_db": float(p.mean()),
            "candidate_db": float(q.mean()),
            "still_rms": rms(base),
            "candidate_rms": rms(cand),
            "ratio": rms(cand) / rms(base),
            "ok": bool(np.all(q >= p) and rms(cand) <= 1.1 * rms(base)),
        }
        (sub / "summary.json").write_text(json.dumps(info, indent=2))
        print(name, info, flush=True)
    from score import save

    save(dest / "motion.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("round")
    parser.add_argument(
        "commands",
        nargs="+",
        choices=["build", "cpu", "metal", "motion", "cpu-sharp", "metal-sharp", "cpu-reference", "metal-reference"]
    )
    args = parser.parse_args()
    dest = REPORT / "integrated" / args.round / "physics"
    dest.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(PKG))
    for action in args.commands:
        if action == "build":
            prepare()
            importlib.invalidate_caches()
        elif action == "motion":
            motion(dest)
        else:
            primary(dest, action.startswith("metal"), action.endswith("-sharp"), action.endswith("-reference"))

"""One external scene at a time. Keep float evidence, retire the derived mesh and textures."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import render

HERE = Path(__file__).resolve().parent
BLENDER = Path(os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender"))


def run(name, blend, root, size=128, spp=64, *, references_only=False, require_lease=False):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    assert blend.is_file()
    lock = Path(os.getenv("NB_BENCH_LOCK", "../../.gpu-bench.lock"))
    try:
        leased = lock.read_text().strip() == str(os.getppid())
    except FileNotFoundError:
        leased = False
    if require_lease and not leased:
        raise RuntimeError("missing GPU lease for scene capture")

    def blender(mode, path):
        log = d / (mode + ".log")
        with log.open("w") as f:
            cmd = [
                HERE / "lock.sh",
                BLENDER,
                "-b",
                "--factory-startup",
                "-Y",
                "-t",
                "4",
                "--python-exit-code",
                "1",
                blend,
                "-P",
                HERE / "external.py",
                "--",
                mode,
                path,
                str(spp),
                str(size),
            ]
            if mode == "ref" and os.environ.get("NB_UNTIMED_CPU") == "1":
                # CPU only, no performance data. Limit time per archive and
                # leave the shared GPU lock free while preparing references.
                status = subprocess.run(
                    cmd[1:], stdout=f, stderr=subprocess.STDOUT, timeout=90, check=False
                ).returncode
            else:
                status = subprocess.run(
                    cmd[1:] if leased else cmd,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode
        if status:
            raise RuntimeError(f"{mode} exited {status} " + log.read_text(errors="replace")[-1000:])

    with blend.open("rb") as file:
        digest = render.hashlib.file_digest(file, "sha256").hexdigest()
    manifest = d / "source.json"
    meta = {"sha256": digest, "spp": spp, "height": size}
    cached = (
        manifest.exists()
        and json.loads(manifest.read_text()) == meta
        and all((d / f).is_file() for f in ("reference.json", "cycles42.npy", "cycles83.npy"))
    )
    if not cached:
        if require_lease:
            raise RuntimeError("reference or input changed while waiting for GPU lease")
        # An interrupted replacement must not leave the old manifest valid.
        manifest.unlink(missing_ok=True)
        blender("ref", d)
        manifest.write_text(json.dumps(meta))
    if references_only:
        return
    if not leased:
        # Avoid retaining the exported mesh and textures during a second
        # queue wait. Release the lock immediately after this one scene.
        child = subprocess.run(
            [
                HERE / "lock.sh",
                sys.executable,
                HERE / "demo.py",
                name,
                blend,
                root,
                str(size),
                str(spp),
                "--leased",
                render.BINARY,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if child.returncode:
            raise RuntimeError(child.stdout[-1500:])
        print(child.stdout, end="", flush=True)
        return
    with tempfile.TemporaryDirectory(prefix="work-", dir=d) as tmp:
        scratch = Path(tmp)
        for a in ("cycles42.npy", "cycles83.npy", "reference.json"):
            shutil.copyfile(d / a, scratch / a)
        try:
            blender("capture", scratch)
            render.render(scratch, leased=leased)
        finally:
            for a in (
                "audit.json",
                "partial-audit.json",
                "run.json",
                "scene.json",
                "metal.log",
                "neo-0.aov",
                "neo.png",
            ):
                if (scratch / a).is_file():
                    shutil.copyfile(scratch / a, d / a)


if __name__ == "__main__":
    args = sys.argv[1:]
    leased = len(args) == 7 and args[-2] == "--leased"
    if leased:
        render.BINARY = Path(args[-1])
        args = args[:-2]
    run(args[0], Path(args[1]), Path(args[2]), *map(int, args[3:]), require_lease=leased)

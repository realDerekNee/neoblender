"""Save a reproducible test and release binary set; no live edits during the build."""

import hashlib, os, sys, shutil, subprocess, re
from pathlib import Path
from slot import base


def stamp():
    h = hashlib.sha256()
    for f in sorted(Path("crates/neoblender-render/src").rglob("*")):
        if f.is_file() and f.suffix in [".rs", ".metal"]:
            h.update(str(f).encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def build(tag):
    d = base / tag
    d.mkdir(exist_ok=True)
    assert not (d / "source").exists()
    target = (base / "cargo").resolve()
    before = stamp()
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(target),
        CARGO_PROFILE_RELEASE_LTO="false",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8",
    )
    flags = ["--release", "--offline", "--locked", "-j", "2", "-p", "neoblender-render"]
    p = subprocess.run(
        ["cargo", "test", *flags, "--lib", "--no-run"], text=True, stderr=subprocess.PIPE, env=env
    )
    print(p.stderr[-2500:], flush=True)
    p.check_returncode()
    exe = Path(re.search(r"Executable unittests .*? \((.+)\)", p.stderr)[1])
    shutil.copy2(exe, d / exe.name)
    bins = ["volume_frames", "gpu_bench", "volume_ir"]
    subprocess.run(
        ["cargo", "build", *flags, *sum((["--example", k] for k in bins), [])], env=env, check=True
    )
    for k in bins:
        shutil.copy2(target / "release/examples" / k, d / k)
    assert stamp() == before
    (d / "source").write_text(before)


if __name__ == "__main__":
    build(sys.argv[1])

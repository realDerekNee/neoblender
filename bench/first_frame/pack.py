"""Build and test a read-only still pipeline pack under a shared GPU lease."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile
import time


def package_name(filename):
    # Leave the machine-local registry ID out of the distribution.
    match = re.fullmatch(r"render-[0-9a-f]+-([0-9a-f]{32})\.metallib", filename)
    if not match:
        raise ValueError("unexpected local Metal archive name")
    return f"render-{match[1]}.metallib"


def compile_or_check(location, build):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HB_", "NB_"))}
    env.update(NB_FIRST_FRAME_TIMING="1", NB_RENDER_CORE="1", NB_FIRST_FRAME_STILL="1",
               NB_BENCH_STOP_ON_RESET="1")
    env["NB_FIRST_FRAME_ARCHIVE" if build else "NB_FIRST_FRAME_BUNDLE"] = str(location)
    start = time.perf_counter()
    p = subprocess.run(["target/release/examples/production", '{"bake_pipelines":true}'],
                       env=env, text=True, stderr=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError(p.stderr)
    required = "archive_miss" if build else "bundle_hit"
    if p.stderr.splitlines().count(f"NB_STAGE {required} 1") != 2:
        raise RuntimeError("could not build or confirm both specializations\n" + p.stderr)
    return (time.perf_counter() - start) * 1000


def build_pack(dest):
    dest = dest.resolve()
    if dest.exists():
        raise FileExistsError("choose a new location for this release")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        local, bundle = Path(tmp) / "build", Path(tmp) / "dist"
        bundle.mkdir()
        build_ms = compile_or_check(local, True)
        files = {}
        for path in sorted(local.glob("*.metallib")):
            name = package_name(path.name)
            if name in files or not path.stat().st_size:
                raise RuntimeError("duplicate or empty archive")
            files[name] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            path.rename(bundle / name)
        if len(files) != 2:
            raise RuntimeError("expected both solid and glass specializations")
        # A new process, a relocated directory and no writable cache.
        verify_ms = compile_or_check(bundle, False)
        manifest = dict(files=files, build_ms=build_ms, verify_ms=verify_ms,
                        os=platform.mac_ver()[0], arch=platform.machine(), still_only=True)
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        bundle.rename(dest)
        return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    print(json.dumps(build_pack(parser.parse_args().dest), indent=2))

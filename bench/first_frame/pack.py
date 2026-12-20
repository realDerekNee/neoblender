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


def valid_bundle_hits(stages, installed, extended=False):
    hits = stages.get("bundle_hit", 0)
    if any(stages.get(k) for k in ("archive_hit", "archive_miss", "bundle_miss")):
        return False
    # A shipped extended pack eagerly binds the same two baseline variants.
    # Only the actual geometry can select additional variants.
    if installed and extended:
        return hits in range(2, 9)
    return hits == (2 if installed else 1)


def compile_or_check(location, build, extended=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HB_", "NB_"))}
    env.update(NB_FIRST_FRAME_TIMING="1", NB_RENDER_CORE="1", NB_FIRST_FRAME_STILL="1",
               NB_BENCH_STOP_ON_RESET="1")
    env["NB_FIRST_FRAME_ARCHIVE" if build else "NB_FIRST_FRAME_BUNDLE"] = str(location)
    start = time.perf_counter()
    request = json.dumps(dict(bake_pipelines=True, extended=extended))
    p = subprocess.run(["target/release/examples/production", request],
                       env=env, text=True, stderr=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError(p.stderr)
    required = "archive_miss" if build else "bundle_hit"
    if p.stderr.splitlines().count(f"NB_STAGE {required} 1") != (8 if extended else 2):
        raise RuntimeError("could not build or confirm all specializations\n" + p.stderr)
    return (time.perf_counter() - start) * 1000


def build_pack(dest, *, extended=False):
    dest = dest.resolve()
    if dest.exists():
        raise FileExistsError("choose a new location for this release")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        local, bundle = Path(tmp) / "build", Path(tmp) / "dist"
        bundle.mkdir()
        build_ms = compile_or_check(local, True, extended)
        files = {}
        for path in sorted(local.glob("*.metallib")):
            name = package_name(path.name)
            if name in files or not path.stat().st_size:
                raise RuntimeError("duplicate or empty archive")
            files[name] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            path.rename(bundle / name)
        if len(files) != (8 if extended else 2):
            raise RuntimeError("incomplete still pack")
        # A new process, a relocated directory and no writable cache.
        verify_ms = compile_or_check(bundle, False, extended)
        manifest = dict(files=files, extended=extended, build_ms=build_ms, verify_ms=verify_ms,
                        os=platform.mac_ver()[0], arch=platform.machine(), still_only=True)
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        bundle.rename(dest)
        return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--extended", action="store_true", help="also package alpha and large-coordinate variants")
    args = parser.parse_args()
    print(json.dumps(build_pack(args.dest, extended=args.extended), indent=2))

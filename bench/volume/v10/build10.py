"""Two build workers. Old binaries referenced by pending jobs are never replaced."""

from pathlib import Path
from fifo10 import install
import os, sys, subprocess, json, hashlib

base = Path("target/vol10")
install(base)
import build

tag = sys.argv[1]
assert tag.replace("-", "").isalnum()
build.build(tag)
directory = base / tag
meta = dict(
    head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    source=build.stamp(),
    binary=hashlib.sha256((directory / "volume_frames").read_bytes()).hexdigest(),
    diff=subprocess.check_output(["git", "diff", "HEAD", "--", "crates"], text=True),
)
(directory / "binary.json").write_text(json.dumps(meta, indent=2) + "\n")
print(tag, meta["head"], meta["binary"])

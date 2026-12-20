"""Use the already populated local release cache, freeze binaries in their own directory."""

from session8 import base, sys
from pathlib import Path
import build

cache = base / "cargo"
if not cache.exists():
    cache.symlink_to("../vol7/cargo", target_is_directory=True)
build.build(sys.argv[1])

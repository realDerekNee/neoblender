"""Optional lossless disk packing between layer captures for resident benchmarks."""

import gzip
import hashlib
from pathlib import Path


def pack(directory, minimum=256 << 20):
    """Pack freshly generated geometry after capture. Keep the input until verified."""
    for name in ("channels.bin", "corners.bin"):
        path = Path(directory) / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size < minimum:
            continue
        target = path.with_suffix(path.suffix + ".gz")
        if target.exists():
            raise FileExistsError(target)
        before = hashlib.sha256()
        with path.open("rb") as source, gzip.open(target, "xb", compresslevel=1) as stream:
            while block := source.read(1 << 20):
                stream.write(block)
                before.update(block)
        with gzip.open(target, "rb") as stream:
            after = hashlib.file_digest(stream, "sha256")
        if after.digest() != before.digest():
            raise ValueError("geometry stream changed")
        if target.stat().st_size < path.stat().st_size:
            path.unlink()
        else:
            target.unlink()

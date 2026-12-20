"""Check or re-expand local archived intermediates. Never writes over an existing file."""

from pathlib import Path
import hashlib, shutil, sys, subprocess, os
from tempfile import NamedTemporaryFile


def visit(directory, expand=False):
    if not __debug__:
        raise RuntimeError("enable assertions for cache verification")
    root = Path("target").resolve()
    n = 0
    total = 0
    for kind in ("artifacts", "binaries", "diagnostics"):
        for row in (directory / f"old-{kind}.log").read_text().splitlines():
            if row.startswith("net "):
                continue
            expected, name, saved = row.split()
            dest = root / name
            z = Path(str(dest) + ".zst")
            assert dest.resolve() == dest and dest.is_relative_to(root) and z.resolve() == z
            if not z.exists() and not dest.exists():
                continue
            if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Existing path differs, retaining both copies of {dest}")
            if not z.is_file():
                continue
            assert (
                z.stat().st_uid == os.getuid() and z.stat().st_nlink == 1 and z.stat().st_size <= 128 * 2**20
            )
            if expand and shutil.disk_usage(dest.parent).free < 9 * 2**30:
                raise SystemExit("Less than 9 GiB free, retain the archives")
            data = subprocess.check_output(["zstd", "-q", "-dc", str(z)])
            assert hashlib.sha256(data).hexdigest() == expected and len(data) == z.stat().st_size + int(saved)
            if expand and not dest.exists():
                with NamedTemporaryFile(dir=dest.parent) as stage:
                    stage.write(data)
                    stage.flush()
                    os.fsync(stage.fileno())
                    assert Path(stage.name).read_bytes() == data
                    shutil.copystat(z, stage.name)
                    os.link(stage.name, dest)
            n += 1
            total += int(saved)
    print("Expanded" if expand else "Verified", n, "local archives. Bytes saved:", total)


if __name__ == "__main__":
    if sys.argv[2:] not in (["verify"], ["expand"]):
        raise SystemExit("Expected PROOF_DIR verify|expand")
    visit(Path(sys.argv[1]), sys.argv[2] == "expand")

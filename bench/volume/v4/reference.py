"""Independent, guarded Cycles batches. Keep existing reference inputs immutable."""

import hashlib
from pathlib import Path
import subprocess
import sys
from lease import root, reference

here = Path(__file__).resolve().parent
blender_python = "/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13"


locks = {
    "kite": "d16e11f33ea4854e4a4bf8db83504b85f09b34bad5fff4bc9591c4a7cafec60b",
    "lantern": "08c1180ee1f9d61e2a89bbd5548f5547656b3c620a4c3425fdfcdb7c2049f9fe",
}


def capture(name):
    data = (here / f"{name}.nb").read_bytes()
    if name in locks:
        assert hashlib.sha256(data).hexdigest() == locks[name]
    dst = root / f"{name}.nb"
    if not dst.exists():
        dst.write_bytes(data)
    assert dst.read_bytes() == data
    reference(name, 1920, 256, 8)
    subprocess.run([blender_python, here.parent / "v2/split.py", name], check=True)


if __name__ == "__main__":
    assert sys.argv[1] in ("rose_feet", *locks)
    capture(sys.argv[1])

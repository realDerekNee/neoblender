"""Only in the extracted bench/physics folder. Apply the local host's GPU protocol."""

from pathlib import Path
from contextlib import redirect_stdout
import os
import sys
import time
import subprocess
import json

args = sys.argv[1:]
# On this preset the independent Blender reference is explicitly CPU only.
if "--background" in args:
    assert "--factory-startup" in args and "paired_cycles.py" in args[args.index("--python") + 1]
    assert Path(args[0]).name == "Blender"
    assert not json.loads(Path(args[-1]).read_text()).get("metal", False)
    os.execv(args[0], args)
assert args[-1] == "metal" and Path(args[0]).name.startswith("probe-")
sys.path.insert(0, "/Users/dereknee/Documents/flowith/neoblender-renderer/tools")
from gpu_lock import gpu_lock  # noqa: E402

request = time.time()
with redirect_stdout(sys.stderr):
    with gpu_lock():
        begin = time.time()
        proc = subprocess.run(args, timeout=225, stdout=1)
        end = time.time()
released = time.time()
receipt = dict(
    pid=os.getpid(),
    binary=Path(args[0]).name,
    requested_at=request,
    acquired_at=begin,
    released_at=released,
    execution_seconds=end - begin,
    held_seconds=released - begin,
    wait_seconds=begin - request,
    method="shared gpu_lock FIFO",
    code=proc.returncode,
)
(Path(args[-2]) / "lease.json").write_text(json.dumps(receipt, indent=2) + "\n")
sys.exit(proc.returncode)

"""Run an R2 probe with this Mac's preflight and exactly one cooperative GPU lease."""

import os
import re
import sys
from pathlib import Path

import quiet

cmd = sys.argv[1:]
exe = Path(cmd[0]).resolve()
probe = bool(re.fullmatch("probe-[0-9]+-[0-9a-f]{12}", exe.name))
if probe:
    assert exe.parent == Path(".audit").resolve() and cmd[-1] == "metal"
else:
    assert exe == Path("/Applications/Blender.app/Contents/MacOS/Blender").resolve()
    assert "--background" in cmd and "--factory-startup" in cmd
assert quiet.LOCK == (Path(__file__).resolve().parents[4] / ".gpu-bench.lock")
for _ in range(12):
    with quiet.prepared_pid() as pid_file:
        status = quiet.run_guarded(cmd, os.environ.copy(), False, True, 900, pid_file)
    if status != 75:
        raise SystemExit(status)
raise SystemExit("R2 still contended after 12 attempts")

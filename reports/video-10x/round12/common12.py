"""Share the R11 exclusive flock and matched native reference runner."""

import sys
from pathlib import Path

p = Path(__file__).resolve().parent
r = p.parents[2] / ".experiment/r12"
q = p.parent / "round11"
sys.path.insert(0, str(q))
from common11 import b  # noqa: E402
import gpu_guard  # noqa: E402

gpu_guard.r = b.r = r
master = gpu_guard.master
b.stock = r.parent / "r11/select"

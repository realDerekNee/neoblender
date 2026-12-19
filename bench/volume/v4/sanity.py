"""Run the actual compiled Metal helper under the same GPU lease as a frame."""

from pathlib import Path
import sys
from lease import run

d = Path("target/vol4")
d.mkdir(parents=True, exist_ok=True)
result = run([sys.argv[1], "guided_slab_conserves_rgb", "--ignored", "--nocapture"], d / "slab.log")
print(result)
assert result.count("guide slab ") == 6 and "1 passed" in result

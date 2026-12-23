"""Run the actual compiled Metal helper under the same GPU lease as a frame."""

from pathlib import Path
import sys
from lease import run

d = Path("target/vol4")
d.mkdir(parents=True, exist_ok=True)
result = run(
    [sys.argv[1], "metal_pt::flight_test::", "--ignored", "--test-threads=1", "--nocapture"], d / "slab.log"
)
print(result)
assert result.count("guide slab ") == 6 and "2 passed" in result and "mesh intervals 1024" in result

"""Run isolated native exports using the original poses and the preserved retry ledger."""

from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "round6"))
import capture6 as capture  # noqa: E402

capture.here = here
capture.tmp = capture.root / ".experiment/r8"

if __name__ == "__main__":
    tag, mode, scene = sys.argv[1:4]
    assert tag.isidentifier() and scene in capture.cases
    radius = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    ids = list(map(int, sys.argv[5:])) or capture.cases[scene]
    for i in ids:
        assert i in capture.cases[scene]
        capture.record(tag, scene, i, 4, radius, mode)

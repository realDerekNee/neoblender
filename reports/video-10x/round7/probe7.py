"""Reuse the frozen acquisition driver with separate output directories."""

import sys
from gate7 import here7 as here
import capture6 as capture

capture.here = here
capture.tmp = capture.root / ".experiment/r7"

if __name__ == "__main__":
    tag, mode, scope = sys.argv[1:4]
    assert tag.isidentifier() and scope in ("blind", "classroom", "all", "first", "rest")
    for scene, ids in capture.cases.items():
        if scope in ("blind", "classroom") and scene != scope:
            continue
        for i in ids:
            if scope == "first" and (scene != "classroom" or i != 103):
                continue
            if scope == "rest" and (scene != "classroom" or i == 103):
                continue
            capture.record(tag, scene, i, 4, 10, mode)

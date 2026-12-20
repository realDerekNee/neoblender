"""Use disjoint frame lists while the initial 3x3 pilot is finishing."""

from ladder import run
from references import frames
import sys

if __name__ == "__main__":
    for n in sys.argv[1:]:
        if n == "phone":
            options = [(256, 100), (512, 100), (1024, 100), (512, 50), (1024, 50), (1024, 25)]
            run([(n, 31, cap, q) for cap, q in options])
        else:
            assert n in ("stage", "perfume")
            run([(n, i, 128, 100) for i in frames if i not in (6, 31, 36)])

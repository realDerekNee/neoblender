"""Full product profile timed under the same binary frozen for the anonymous edition."""

from session8 import base, align
import trial
import sys, json
from search8 import order


def run(tag):
    f = json.loads((base / tag / "freeze.json").read_text())
    for n, size in (("phone", 7), ("stage", 6), ("perfume", 3)):
        align(n)
        trial.run(tag, "take", n, *f[n], size, order)


if __name__ == "__main__":
    run(sys.argv[1])

"""One bisection of each bracket after the initial grid. Timing and gates are unchanged."""

from session8 import align, base, cycles
import ladder, trial
from search8 import prepare, order, check
from quality8 import assess
from pathlib import Path
import sys

# Start from the weakest frame at the next higher Cycles setting.
brackets = [("phone", 768, 60), ("stage", 48, 56), ("perfume", 96, 1)]


def screen():
    cycles([(n, i, cap, 100) for n, cap, i in brackets])
    for n, cap, i in brackets:
        if not assess(n, i, ladder.path(n, i, cap, 100))["numeric"]:
            print(n, cap, "failed", i, flush=True)
            continue
        cycles([(n, j, cap, 100) for j in order if i != j])


def native(tag):
    align("perfume")
    variant = tag + "-96-0"
    prepare(tag, variant)
    seen, bad = check("perfume", variant)
    if not seen:
        trial.run(variant, "study", "perfume", 96, 0, 1, [31])
        seen, bad = check("perfume", variant)
    if not bad:
        trial.run(variant, "study", "perfume", 96, 0, 6, order)


if __name__ == "__main__":
    if sys.argv[1] == "cycles":
        screen()
    else:
        native(sys.argv[1])

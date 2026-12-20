"""Matched causal tests. Replay the same seeds on the same frame and budgets.
Only scratch copies differ. Material experiments are not proposed edits.
"""

from run12 import *
from routes import native, cycles, matrix, paired, contrast, save, out
from intervals import PARTS
import numpy as np, re


def variant(name):
    src = scene(36).read_text()
    if name == "absorber":
        src, n = re.subn(
            r"liquid_scatter=\([^)]+\),liquid_absorb=\([^)]+\)",
            "liquid_scatter=(0,0,0),liquid_absorb=(1.52,2.32,3.28)",
            src,
        )
        assert n == 1
    elif name == "opaque-alpha":
        assert src.count('mat("clear_glass",') == 3
        src = src.replace('mat("clear_glass",', 'mat("clear_glass",alpha=1,')
    elif name == "no-outer":
        assert src.count("fog=0.024,") == 1
        src = src.replace("fog=0.024,", "fog=0,")
    elif name == "mute-key":
        src, n = re.subn(r'(light_area\("p108".*?,energy=)70,', r"\g<1>0,", src)
        assert n == 1
    else:
        raise ValueError(name)
    d = root / (name + ".nb")
    assert not d.exists() or d.read_text() == src
    d.write_text(src)
    return d


def batch(name, run, n=16):
    jobs = [
        [36, 796, 707, 32, 32, 1024, s, refs / f"{name}-{s}.npz"]
        for s in (141211 + 1193 * i for i in range(n))
    ]
    rows = [[36, f"n-{61001+1031*i}", 1024, 61001 + 1031 * i, 806, 717, 12, 12] for i in range(n)]
    source = variant(name)
    reference("cy-" + name, jobs, runner=run, control=name)
    launch(run, name, rows, NB_BRANCH_LEDGER=1, source=source)


def results(names, n=16):
    rows = []
    ledger = []
    means = []
    effects = []
    interaction = []
    for name in ["normal", *names]:
        base = name == "normal"
        d = root / ("clean-stock" if base else name)
        label = "fresh" if base else name
        r, e = native(d, "neo-" + name)
        rows += [row for row in r if row["seed"] < 61001 + n * 1031]
        ledger += [row for row in e if row["seed"] < 61001 + n * 1031]
        paths = sorted(refs.glob(label + "-*.npz"))[:n]
        rows += cycles(paths, "cy-" + name, np.s_[10:22, 10:22])
        a, b = matrix(rows, "neo-" + name), matrix(rows, "cy-" + name)
        assert len(a) == len(b) == n
        means += contrast(a, b, name)
        if base:
            a0, b0 = a, b
        else:
            effects += paired(a - a0, "neo-" + name)
            effects += paired(b - b0, "cy-" + name)
            interaction += contrast(a - a0, b - b0, name)
    for f, data in zip(
        ("seeds", "ledger", "ci", "paired", "interaction"), (rows, ledger, means, effects, interaction)
    ):
        save(out / ("control-" + f + ".csv"), data)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        results(sys.argv[2:])
    else:
        for group in sys.argv[1:]:
            with ticket("controls-" + group, 135) as run:
                for name in group.split(","):
                    if name == "ledger":
                        baseline("clean", run)
                    else:
                        batch(name, run)

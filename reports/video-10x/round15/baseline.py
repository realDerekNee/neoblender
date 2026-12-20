"""R8-only controls for R15 using the verified shutter driver and public FIFO."""

from pathlib import Path
import sys

docs = Path(__file__).resolve().parent
prev = docs.parent / "round14"
root = docs.parents[2]
work = root / ".experiment/r15"
sys.path.insert(0, str(prev))
import run14 as d  # noqa: E402

# common.r keeps the single private handoff shared by every worker on this branch.
d.r = d.b.r = work
d.p = d.common.p = docs
d.b.stock = root / ".experiment/r14/r8/base"
shared_ticket = d.ticket


def ticket(name):
    return shared_ticket("R15-" + name)


d.ticket = ticket


def controls(args):
    seal = d.b.read(docs / "base-build.json")
    assert seal == d.b.read(prev / "r8/base-build.json")
    assert d.b.digest(d.b.stock) == seal["exe"]
    (work / "cache").mkdir(exist_ok=True, parents=True)
    for task in args:
        key, method = task.split("-")
        assert key in ("cloister", "cone") and method in ("ref", "64")
        tag = key + ("-ref256" if method == "ref" else "-64")
        assert not (docs / (tag + ".json")).exists() and not (work / tag).exists()
        if method == "ref":
            d.reference(key)
        else:
            d.film(key)


if __name__ == "__main__":
    controls(sys.argv[1:])

"""Developer films selected solely by measured preflight. Use the original immutable runner."""

from probe import here, case, master, b
import run11 as engine
import sys


def execute():
    assert engine.fixed() == b.read(here.parent / "freeze.json")
    table = b.read(here / "probes.json")["cases"]
    active = [k for k, v in table.items() if not v["veto"]]
    assert active == ["flacon", "ship"]
    for k in active:
        if len(sys.argv) > 1 and k not in sys.argv[1:]:
            continue
        d = case(k)
        assert all(b.digest(d / name) == h for name, h in table[k]["inputs"].items())
        with master("round11-positive-" + k) as (fd, meter):
            for auto in (True, False):
                engine.deliver(fd, k, d, auto)
            engine.references(fd, k, d)
        b.save(here.parent / (k + "-lock.json"), meter)
        if (here.parent / (k + "-proposal.mp4")).exists():
            (here.parent / (k + "-proposal-64.mp4")).symlink_to(k + "-64.mp4")


if __name__ == "__main__":
    execute()

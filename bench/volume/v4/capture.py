"""Single-take holdout, regression frames and short leases for each shot."""

from pathlib import Path
import hashlib
import sys
from movie import render
from reference import capture, locks
import takes

base = Path("target/vol4")
here = Path(__file__).parent
film = base / "film"
study = ("crescent", "rose_feet", *locks)


def still(name):
    folder = film / name
    src = (here.parent / "v3" if name == "crescent" else here) / (name + ".nb")
    data = src.read_bytes()
    if name in locks:
        assert hashlib.sha256(data).hexdigest() == locks[name]
    if (folder / "035.png").exists() or (folder / "cost.jsonl").exists():
        raise FileExistsError(f"keeping first take of {name}")
    render(folder, [("035", data.decode())], 208)
    assert (folder / "035.nb").read_bytes() == data
    if name in locks:
        capture(name)


if __name__ == "__main__":
    takes.film = film
    takes.batch.update({"phone": 6, "stage": 5, "perfume": 3})
    for action in sys.argv[1:]:
        if action in study:
            still(action)
        elif action in ("keys", "movies"):
            for n in takes.batch:
                takes.shots(n, action == "keys")
        else:
            raise ValueError(action)

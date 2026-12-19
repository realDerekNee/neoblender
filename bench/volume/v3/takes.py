"""Locked recipes, one process at a time. Run from repository root with v2 on PYTHONPATH."""

from pathlib import Path
import sys
import hashlib
import subprocess
import json
from lease import root, reference
from movie import render
from products import shot

here = Path(__file__).parent
base = Path("target/vol3")
film = base / "film"
glass = 208
samples = {"phone": 640, "stage": 112, "perfume": glass, "crescent": glass, "flask": glass, "profile": 112}
batch = {"phone": 6, "stage": 4, "perfume": 2}
heldout = "crescent"
blpy = Path("/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13")


def new_case(name):
    scene = here / (name + ".nb")
    if name == heldout:
        digest = hashlib.sha256(scene.read_bytes()).hexdigest()
        assert digest == (here / "crescent.sha256").read_text().split()[0]
        print("locked", digest, flush=True)
    d = film / name
    record = d / "cost.jsonl"
    if record.exists():
        rows = [json.loads(l) for l in record.read_text().splitlines()]
        assert len(rows) == 1 and rows[0]["spp"] == samples[name] and (d / "035.png").exists()
        assert scene.read_bytes() == (d / "035.nb").read_bytes()
    else:
        if (d / "035.png").exists():
            raise RuntimeError("Unlogged frame exists, inspect before proceeding")
        render(d, [("035", scene.read_text())], samples[name])


def blind():
    new_case(heldout)
    p = root / (heldout + ".nb")
    src = (here / p.name).read_bytes()
    if p.exists():
        assert p.read_bytes() == src
    else:
        p.write_bytes(src)
    reference(heldout, 1920, 256, 8)
    subprocess.run([blpy, here.parent / "v2" / "split.py", heldout], check=True)


def shots(name, keys_only):
    folder = film / name
    table = folder / "cost.jsonl"
    done = {}
    if table.exists():
        for l in table.read_text().splitlines():
            row = json.loads(l)
            i = int(row["name"])
            assert i not in done and row["spp"] == samples[name] and row.get("minimum", 80) == 80
            assert (folder / f"{i:03d}.nb").read_text() == shot(name, i / 59)
            assert (folder / f"{i:03d}.png").exists()
            done[i] = row
    # Fixed checkpoints. Frame 36 stays in position two within a lease.
    order = [0, 35, 59] if keys_only else range(60)
    queue = [i for i in order if i not in done]
    n = batch[name]
    for k in range(0, len(queue), n):
        frames = [(f"{i:03d}", shot(name, i / 59)) for i in queue[k : k + n]]
        render(folder, frames, samples[name], name == "phone", minimum=80)


if __name__ == "__main__":
    for action in sys.argv[1:]:
        if action == "blind":
            blind()
        elif action in ("keys", "movies"):
            for n in batch:
                shots(n, action == "keys")
        elif action in ("flask", "profile"):
            new_case(action)
        else:
            raise ValueError(action)

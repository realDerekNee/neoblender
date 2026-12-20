"""Archive the raw linear color intervention. Zero XOR means identical component bits."""

from pathlib import Path
import numpy as np
from hashlib import sha256
import json
import sys

p = Path(__file__).resolve().parent
r = p.parents[2] / ".experiment/r13"
modes = ("ordinary", "legacy", "lobes", "common")
file = p / "cone-F100-acc.npz"
evidence = json.loads((p / "equivalence.json").read_text())
trials = {t["mode"]: t for t in evidence["comparisons"] if t["scene"] == "cone" and t["first"] == 100}


def archive():
    items = {}
    for mode in modes:
        case = trials[mode]
        path = r / case["file"]
        acc = np.fromfile(path.parent / "c.f32", "<u4").reshape(-1, 4)
        if mode == "ordinary":
            items[mode] = acc
        else:
            items[mode] = acc ^ items["ordinary"]
        rgba = np.fromfile(path, "u1", 1920 * 1080 * 4).reshape(1080, 1920, 4)
        items[mode + "_rgba"] = rgba
    np.savez_compressed(file, **items)


def verify():
    with np.load(file, allow_pickle=False) as store:
        ordinary = store["ordinary"]
        base = store["ordinary_rgba"]
        assert ordinary.shape == (1920 * 1080, 4)
        for mode in modes:
            trial = trials[mode]
            count = trial["aov"]["c"]
            arr = store[mode] if mode == "ordinary" else store[mode] ^ ordinary
            assert sha256(arr.tobytes()).hexdigest() == count["sha"]
            diff = abs(arr.view("<f4") - ordinary.view("<f4")) / 64
            assert np.count_nonzero(np.any(diff[:, :3] != 0, 1)) == count["changed"]
            assert np.count_nonzero(diff[:, 3]) == count["aux"]
            assert float(diff[:, :3].max()) == count["max_change"]
            raw = store[mode + "_rgba"]
            assert sha256(raw.tobytes()).hexdigest() == trial["sha"][0]
            assert int(np.any(raw != base, 2).sum()) == trial["changed"][0]
            if mode in ("common", "lobes"):
                assert np.array_equal(arr[:, :3], ordinary[:, :3])
                assert np.array_equal(base, raw)
            print(mode, count["changed"], count["max_change"], trial["changed"][0])
        assert trials["legacy"]["config"][0] == [4, 7] and trials["lobes"]["config"][0] == [4, 5]


if __name__ == "__main__":
    if "--verify" not in sys.argv:
        archive()
    verify()

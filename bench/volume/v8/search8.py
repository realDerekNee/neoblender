"""Search a discrete grid with early rejection. Keep the full series for every passing setting."""

from session8 import base, scenes, align
import sys, json
import quality8 as q
from references import frames
from evidence import load
import trial

order = [31, 36, 6, 60, 16, 21, 26, 1, 11, 41, 46, 51, 56]
assert sorted(order) == list(frames)
tiers = {
    "phone": [(640, 80), (1024, 80), (2048, 80), (4096, 80)],
    "stage": [(16, 0), (32, 0), (48, 0), (64, 0), (80, 0), (112, 0)],
    "perfume": [(32, 0), (64, 0), (128, 0), (256, 0), (1024, 128), (1792, 144), (2048, 144)],
}


def prepare(src, tag):
    d = base / tag
    if tag == src:
        return
    d.mkdir(exist_ok=True)
    for item in ("source", "volume_frames"):
        link = d / item
        if not link.exists():
            link.symlink_to("../" + src + "/" + item)
        assert link.samefile(base / src / item)


def check(n, tag):
    folder = base / tag / "study" / n
    ledger = folder / "cost.jsonl"
    seen = set()
    bad = []
    for r in load(ledger) if ledger.exists() else []:
        i = int(r["name"]) + 1
        assert i not in seen and i in order
        seen.add(i)
        a = q.assess(n, i, folder / (r["name"] + ".png"))
        if not a["numeric"]:
            bad.append(i)
    return seen, bad


def run(src, n, detail):
    align(n)
    numeric = False
    for spp, minimum in tiers[n]:
        if minimum and n == "perfume" and not detail:
            break
        if numeric and not minimum:
            continue
        tag = f"{src}-{spp}-{minimum}"
        if (spp, minimum) == tiers[n][-1] and n != "perfume" or (spp, minimum) == (1792, 144):
            tag = src
        prepare(src, tag)
        # Under 128 spp six frames fit comfortably within a short lease.
        size = 4 if n == "phone" else 6 if n == "stage" or spp <= 128 else 3
        while True:
            seen, bad = check(n, tag)
            todo = [i for i in order if i not in seen]
            print(n, tag, "tested", len(seen), "failed", bad, flush=True)
            if bad:
                break
            if not todo:
                if n != "perfume" or not detail:
                    return
                numeric = True
                if minimum:
                    return
                break
            batch = todo[:size] if seen else todo[:1]
            trial.run(tag, "study", n, spp, minimum, size, batch)


if __name__ == "__main__":
    for n in sys.argv[2:]:
        run(sys.argv[1], n, True)

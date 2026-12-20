"""Post-fence sample counts for all non-deferred upstream temporal passes."""

from collections import Counter

kinds = ("observed", "guide", "repairs")


def parse(lines):
    out = []
    for line in lines:
        if not line.startswith("gpu_done "):
            continue
        name, kind, w, h, pixels, total, wrong, *words = line.split()
        bins = {a: int(b) for a, b in (x.split("=") for x in words)}
        out.append(
            dict(
                kind=kind,
                width=int(w),
                height=int(h),
                checked=int(pixels),
                done=int(total),
                wrong=int(wrong),
                hist=bins,
            )
        )
    return out


def check(counters, program):
    hist = {k: Counter() for k in kinds}
    for a in counters:
        assert a["kind"] in kinds and 0 < a["checked"] <= a["width"] * a["height"]
        if a["kind"] != "repairs":
            assert a["checked"] == a["width"] * a["height"]
        assert a["checked"] == sum(a["hist"].values())
        assert all(0 <= int(n) <= 2048 and count > 0 for n, count in a["hist"].items())
        assert a["done"] == sum(int(n) * count for n, count in a["hist"].items())
        hist[a["kind"]].update(a["hist"])
    assert sum(a["kind"] == "observed" for a in counters) == program["keys"] > 0
    done = {k: sum(int(s) * n for s, n in hist[k].items()) for k in kinds}
    for k in kinds:
        assert done[k] == sum(x["done"] for x in counters if x["kind"] == k)
    mismatches = sum(x["wrong"] for x in counters)
    return dict(
        done=done,
        total=sum(done.values()),
        wrong=mismatches,
        matched=(not mismatches and all(done[k] == program[k] for k in kinds)),
    )

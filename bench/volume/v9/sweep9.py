"""Diagnostic only. Sweep natural sample counts on padded windows, never use their timings."""

from run9 import base, align, slot
from locations9 import sites, match
from evidence import table
import numpy as np, sys


def sweep(tag, n, levels):
    align("perfume")
    d = base / tag / f"sweep-{n}"
    d.mkdir(exist_ok=True)
    jobs = []
    for cap in levels:
        for i in sites:
            p = d / f"{i}-{cap}"
            if not p.with_suffix(".samples").is_file():
                jobs.append(
                    (
                        base.parent / f"vol5/edition/perfume/{i-1:03d}.nb",
                        p,
                        cap,
                        42,
                        944,
                        384 if i == 6 else 460,
                        112,
                        192,
                    )
                )
    while jobs:
        m = d / "manifest"
        take = jobs[:12]
        m.write_text("".join(" ".join(map(str, r)) + "\n" for r in take))
        exe = next((base / tag).glob("neoblender_render-*"))
        log, _ = slot.dispatch(
            [exe, "volume_probe", "--ignored", "--test-threads=1", "--nocapture"],
            d / "log",
            test=True,
            NB_VOLUME_PROBE=str(m),
            NB_DUMP_AOV=str(d / "tmp"),
            NB_PROBE_VARIANCE="1",
            DENOISE="1",
            NB_CORE_PACK="1",
            NB_CORE_FOCUS=str(n),
            NB_ADAPTIVE=".01",
            NB_DEBUG="1",
        )
        assert log.count("PROBE ") == len(take)
        jobs = jobs[len(take) :]
    rows = []
    for cap in levels:
        group = []
        for i in sites:
            p = d / f"{i}-{cap}"
            a = np.fromfile(p.with_suffix(".samples"), "<u2")
            assert len(a) == 112 * 192 and a.min() == n and a.max() == cap
            r, _ = match(i, str(cap), p.with_suffix(".png"), 944, 384 if i == 6 else 460)
            group.append(r)
        rows.extend(group)
        count, hit, exact, rep = [sum(r[k] for r in group) for k in ("count", "hit", "exact", "shared_hit")]
        print(
            n,
            cap,
            count,
            hit,
            exact,
            rep,
            round(2 * hit / (138 + count), 4),
            [round(r["f1"], 4) for r in group],
            flush=True,
        )
    table(d / "sweep.csv", rows)


if __name__ == "__main__":
    sweep(sys.argv[1], int(sys.argv[2]), list(map(int, sys.argv[3:])))

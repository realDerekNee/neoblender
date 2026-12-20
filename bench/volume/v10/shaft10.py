"""Diagnostic cap sweep. Results are not used as timed images."""

from film10 import *
from assess10 import extras, pair, cycles, load, hero, dump, classify
from pathlib import Path
import numpy as np

d = base / "captures" / "shaft"
d.mkdir(exist_ok=True)
manifest = d / "list"
n, i = "stage", 60
caps = [64, 80, 112, 128, 160, 192, 256]
release = "clear"
pilot = 24


def sample():
    lines = []
    for cap in caps:
        stem = d / str(cap)
        if not stem.with_suffix(".samples").exists():
            lines.append(f"target/vol5/edition/stage/059.nb {stem} {cap} 42\n")
    if not lines:
        return
    manifest.write_text("".join(lines))
    exe = next((base / release).glob("neoblender_render-*"))
    no_switches()
    log, _ = slot.dispatch(
        [exe, "volume_probe", "--ignored", "--test-threads=1", "--nocapture"],
        d / "driver.log",
        test=True,
        min_disk=6,
        NB_BENCH_MIN_DISK_MIB="4096",
        NB_PROBE_CYCLES_JSON=str(get_scene(n)),
        NB_VOLUME_PROBE=str(manifest),
        NB_DUMP_AOV=str(d / "temp"),
        DENOISE="1",
        NB_CORE_PACK="1",
        NB_CORE_FOCUS=str(pilot),
        NB_ADAPTIVE=".01",
        NB_DEBUG="1",
    )
    assert log.count("PROBE ") == len(lines)


def score():
    rows = []
    t = load(hero(n, i))
    c = load(cycles[n, i]["path"])
    for cap in caps:
        p = d / f"{cap}.png"
        r = pair(n, i, p)
        for ext, a in [("", load(p)), ("cy_", c)]:
            r.update({ext + k: v for k, v in extras(n, i, a, t).items()})
        r.update(pilot=pilot, cap=cap, deficits=" ".join(classify(r)))
        rows.append(r)
        print(
            cap,
            r["deficits"],
            np.round([r[k] for k in ["full", "frozen", "worst", "soft", "bias", "left", "left_rmse"]], 4),
        )
    dump(base / "shaft.csv", rows)


if __name__ == "__main__":
    assert slot.turn.__name__ == "fifo"
    sample()
    score()

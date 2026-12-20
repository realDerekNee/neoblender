"""Short, instrumented GPU captures. Never use these for speed."""

from film10 import *


def probe(tag, name, n, cap, pilot, frames, rect=()):
    d = base / "captures" / name
    d.mkdir(parents=True, exist_ok=True)
    manifest = d / "list"
    steps = []
    for i in frames:
        stem = d / f"{n}-{i}"
        if not stem.with_suffix(".samples").exists():
            steps.append((base.parent / "vol5/edition" / n / f"{i-1:03d}.nb", stem, cap, 42, *rect))
    if not steps:
        return
    assert len(steps) <= 4
    manifest.write_text("".join(" ".join(map(str, row)) + "\n" for row in steps))
    exe = next((base / tag).glob("neoblender_render-*"))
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
        NB_PROBE_VARIANCE="1",
        DENOISE="1",
        NB_CORE_PACK="1",
        NB_CORE_FOCUS=str(pilot),
        NB_ADAPTIVE=".01",
        NB_DEBUG="1",
    )
    assert log.count("PROBE ") == len(steps)
    print(name, [str(t[1]) for t in steps])


if __name__ == "__main__":
    for arg in sys.argv[2:]:
        name, n, cap, pilot, *frames = arg.split(",")
        probe(sys.argv[1], name, n, int(cap), int(pilot), list(map(int, frames)))

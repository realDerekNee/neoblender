"""Per-pixel source data from separate untimed captures."""

from run9 import base, slot, align
import sys


def capture(tag, n, i, spp, minimum, seed=42):
    align(n)
    binary = next((base / tag).glob("neoblender_render-*"))
    d = base / tag / f"probe-{n}-{i}-{spp}-{minimum}"
    d.mkdir(exist_ok=True, parents=True)
    if (d / "out.clean").exists():
        return d
    src = base.parent / "vol5/edition" / n / f"{i-1:03d}.nb"
    manifest = d / "manifest"
    manifest.write_text(f"{src} {d/'out'} {spp} {seed}\n")
    flags = dict(NB_DUMP_AOV=str(d / "work"), NB_VOLUME_PROBE=str(manifest), DENOISE="1")
    if minimum:
        flags.update(NB_CORE_FOCUS=str(minimum), NB_CORE_PACK="1", NB_ADAPTIVE=".01", NB_DEBUG="1")
    log, _ = slot.dispatch(
        [binary, "volume_probe", "--ignored", "--test-threads=1", "--nocapture"],
        d / "log",
        test=True,
        **flags,
    )
    assert log.count("PROBE ") == 1 and (d / "out.clean").exists()
    print(log.split("PROBE ")[-1][:120], flush=True)
    return d


if __name__ == "__main__":
    for task in sys.argv[1:]:
        tag, n, *args = task.split(",")
        capture(tag, n, *map(int, args))

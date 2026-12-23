"""Record all liquid pilot moments before either refinement decision."""

from run9 import base, slot, align
import sys


def run(tag, spp):
    align("perfume")
    d = base / tag / f"moments-{spp}"
    d.mkdir(exist_ok=True)
    m = d / "manifest"
    files = [
        (base.parent / f"vol5/edition/perfume/{i-1:03d}.nb", d / str(i), spp, 42)
        for i in [6, 31, 36]
        if not ((d / f"{i}.moment").exists() or (d / f"{i}.moment.gz").exists())
    ]
    if not files:
        return
    m.write_text("".join(" ".join(map(str, row)) + "\n" for row in files))
    exe = next((base / tag).glob("neoblender_render-*"))
    data, _ = slot.dispatch(
        [exe, "volume_probe", "--ignored", "--test-threads=1", "--nocapture"],
        d / "log",
        test=True,
        NB_VOLUME_PROBE=str(m),
        DENOISE="1",
        NB_PROBE_VARIANCE="1",
        NB_DUMP_AOV=str(d / "scratch"),
    )
    assert data.count("PROBE ") == len(files)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))

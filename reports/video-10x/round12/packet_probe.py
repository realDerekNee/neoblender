"""Short trials on developer material only. Capture both timings and pre-encode differences."""

from common12 import p, r, b, master
import sys
import numpy as np


def compare(a, ref, n):
    x, y = [np.memmap(f, "u1", "r").reshape(n, 1080, 1920, 4) for f in (a, ref)]
    d = np.abs(x.astype("i2") - y)[:, :, :, :3]
    return dict(
        pixels_changed=int((d.max(3) > 0).sum()),
        maximum=int(d.max()),
        mae=float(d.mean()),
        same=bool(np.array_equal(x, y)),
    )


def execute(version):
    base = r / ("pilot-" + version)
    base.mkdir()
    ledger = {}
    exe = r / version
    with master("development-packet-" + version) as (fd, meter):
        for k in ["flacon", "tea", "pendant"]:
            folder = base / k
            folder.mkdir()
            d = r.parent / "r10" / k if k == "flacon" else r.parent / "r11" / k
            sample = ledger[k] = {}
            n = 4
            for label in ("control", "ordered4", "ordered2", "ordered8", "one", "repeat"):
                cmd = b.stock if label == "control" else exe
                v = label[-1] if label.startswith("ordered") else "1"
                out = folder / (label + ".rgba")
                job, lines = b.run(
                    fd,
                    [cmd, d, "1920", "1080", "64", "raw64", "105", str(n), out],
                    folder / (label + ".log"),
                    NB_ANIM_ORDERED_PACKET=v,
                )
                sample[label] = job
                if not job["code"]:
                    job["sha"] = b.digest(out)
                    for ref in ["control", "one", "ordered4"]:
                        path = folder / (ref + ".rgba")
                        if label != ref and path.exists() and path.stat().st_size == n * b.N:
                            job[ref] = compare(out, path, n)
                print(
                    k,
                    label,
                    round(job["seconds"], 3),
                    job.get("control", "-"),
                    job.get("ordered4", "-"),
                    flush=True,
                )
                b.save(base / "progress.json", ledger)
    b.save(p / (version + "-pilot.json"), dict(meter=meter, exe=b.digest(exe), cases=ledger))


if __name__ == "__main__":
    execute(sys.argv[1])

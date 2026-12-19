"""Test the exact same preflight on old material, not on the three holdouts."""

from common12 import p, r, b, master
import run12 as app
import sys

if __name__ == "__main__":
    name = sys.argv[1]
    base = r / ("dev-" + name)
    base.mkdir()
    b.stock = r / name
    logs = {}
    with master("dev-screen-" + name) as (fd, meter):
        for k in ["quay", "tea"]:
            d = r.parent / "r11" / k
            folder = base / k
            folder.mkdir()
            w = logs[k] = dict(probes=app.preflight(fd, d, folder))
            if k == "quay":
                for packet in (1, 4, 2, 1):
                    sub = folder / str(len(w))
                    sub.mkdir()
                    src, jobs = app.raw(fd, d, sub, "compare", 1920, 1080, 105, 2, packet)
                    digest = b.digest(src[0][0])
                    w[str(len(w))] = dict(packet=packet, jobs=jobs, sha=digest)
                    print("quay", packet, jobs[-1]["seconds"], jobs[-1]["config"], digest[:10], flush=True)
            b.save(base / "progress.json", logs)
    b.save(p / ("calibration-" + name + ".json"), dict(meter=meter, exe=b.digest(b.stock), logs=logs))

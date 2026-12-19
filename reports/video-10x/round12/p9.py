"""P9, directly on the unencoded candidate, no delivery or fallback."""

from common12 import p, r, b
from single12 import measure as master
import sys
import numpy as np
from zipfile import ZipFile, ZIP_DEFLATED


def measure(im, ref):
    e = im - ref
    ps = 20 * np.log10(255 / np.sqrt((e**2).mean(axis=(1, 2, 3))))
    dynamic = abs(np.diff(ref, axis=0)).max(-1) > 16
    moving = [abs(frame[d]).mean() for frame, d in zip(e[1:], dynamic, strict=True)]
    return dict(
        psnr=ps.mean(),
        min=float(ps.min()),
        f03=ps[3],
        temporal=np.sqrt((np.diff(e, axis=0) ** 2).mean()),
        centre=abs(e[:, 32:96, 48:144]).mean(),
        moving=np.mean(moving),
    )


def assess(archive):
    with ZipFile(archive) as z:

        def get(name):
            return (
                np.frombuffer(z.read(name + ".rgba"), "u1").reshape(17, 128, 192, 4)[..., :3].astype("f8")
            )

        result = {key: measure(get(key), get("reference")) for key in ("still", "candidate")}
    print(archive.name, result, flush=True)
    return result


def execute(name):
    dest = p / "p9"
    dest.mkdir(exist_ok=True)
    rows = {}
    exe = r / ("p9-" + name)
    meters = []
    for rad in [16, 0]:
        with master("P9-" + name + "-" + str(rad)) as (fd, meter):
            tag = f"{name}-{rad}"
            folder = r / ("motion-" + tag)
            folder.mkdir()
            job, lines = b.run(
                fd,
                [exe, p / "motion.json", folder],
                folder / "driver.log",
                NB_ANIM_TRANSPORT_RIGID="1",
                NB_ANIM_TRANSPORT_TIMINGS="1",
                PHYS_SPEC=f"{rad},queue1",
            )
            assert not job["code"]
            report = next(__import__("json").loads(t[10:]) for t in lines if t.startswith("transport "))
            assert report["compensated"] and report["radius"] == rad
            rows[tag] = dict(job=job, report=report)
        meters.append(meter)
    for tag, row in rows.items():
        folder = r / ("motion-" + tag)
        f = dest / (tag + ".zip")
        with ZipFile(f, "x", compression=ZIP_DEFLATED, compresslevel=1) as z:
            for path in sorted(folder.iterdir()):
                z.write(path, path.name)
        row["metrics"] = assess(f)
        row["sha"] = b.digest(f)
    b.save(dest / (name + ".json"), dict(meters=meters, exe=b.digest(exe), cases=rows))


if __name__ == "__main__":
    execute(sys.argv[1])

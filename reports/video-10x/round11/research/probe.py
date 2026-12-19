"""Post-blind developer controls. No scene or image from the blind set is read."""

from pathlib import Path
import sys
import json
import time
from hashlib import sha256
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from common11 import b, r, old  # noqa: E402
from gpu_guard import master  # noqa: E402
from audit11 import witness, WITNESS  # noqa: E402

w = r / "controls"
shots = ("washer", "flacon", "ship", "carom")
configs = [
    ("standard", "16,queue1", 4),
    ("single", "0,queue1", 4),
    ("near", "4,queue1", 4),
    ("dense", "16,queue1", 8),
    ("strata", "10,sail", 4),
]


def case(k):
    return r.parent / "r4/blind" if k == "ship" else old(k)


def render(fd, d, folder, spec, spp, frame, legacy=False):
    folder.mkdir()
    out = folder / "one.rgba"
    program = r / ("transport" if legacy else "rigid")
    job, lines = b.run(
        fd,
        [program, d, "1920", "1080", str(spp), "roll", "0", "240", out],
        folder / "one.log",
        NB_ANIM_TRANSPORT=spec,
        NB_ANIM_SHOT_SPAN=f"{frame},1",
        NB_ANIM_TRANSPORT_TIMINGS="1",
        NB_ANIM_TRANSPORT_RIGID=str(int(not legacy)),
        NB_ANIM_TRANSPORT_RETRY="1",
    )
    job.update(spec=spec, budget=spp, frame=frame, valid=False)
    if job["code"]:
        return job, out
    rec = json.loads(next(x[10:] for x in lines if x.startswith("transport ")))
    rad = int(spec.split(",")[0])
    assert rec["radius"] == rad and rec["start"] == frame - rad and len(rec["bins"]) == 2 * rad + 1
    assert (
        job["result"]["frames"] == 1 and out.stat().st_size == b.N and rec["outputs"][0]["frame"] == frame
    )
    job.update(
        valid=True,
        hash=b.digest(out),
        radius=rad,
        seconds_paths=sum(rec["path_seconds"]),
        paths_per_pixel=rec["bins"][rad][3] / (1920 * 1080),
        memory=rec["packet_bytes"],
        compensated=rec.get("compensated", False),
        slots=len(rec["bins"]),
        slot_retries=[x for x in lines if x.startswith("slot_retry ")],
    )
    return job, out


def execute():
    w.mkdir()
    rows = {}
    with master("round11-developer-probes") as (fd, meter):
        for k in shots:
            dest = w / k
            dest.mkdir()
            d = case(k)
            info = rows[k] = dict(
                variants={},
                inputs={
                    x.name: b.digest(x)
                    for x in d.iterdir()
                    if x.is_file() and x.suffix in (".glb", ".png", ".json")
                },
            )
            print(k, "F111", flush=True)
            start = time.perf_counter()
            job, out = render(fd, d, dest / "standard", "16,queue1", 4, WITNESS)
            info["variants"]["standard"] = job
            if job["valid"]:
                info["veto"] = witness(fd, d, dest, {WITNESS: (out, 0)}, info)
                info["decision_s"] = time.perf_counter() - start
            else:
                info["veto"] = ["driver_failure"]
            print(k, info.get("decision_s"), info["veto"], flush=True)
            b.save(w / "progress.json", rows)
        for k in shots:
            folder = w / k
            d = case(k)
            info = rows[k]
            if k in ("washer", "flacon"):
                job, out = render(fd, d, folder / "identity", "16,queue1", 4, 16, True)
                info["identity"] = job
                if job["valid"]:
                    a = b.pixels((r / ("pilot-" + k) / "16,queue1/roll.rgba", 16))
                    x = np.abs(np.frombuffer(a, "u1").astype("i2") - np.fromfile(out, "u1")).reshape(-1, 4)
                    job.update(
                        sequence_sha=sha256(a).hexdigest(),
                        different_pixels=int(np.count_nonzero(x.max(1))),
                        max_delta=int(x.max()),
                        mae=float(x[:, :3].mean()),
                    )
            for tag, spec, spp in configs[1:]:
                print(k, tag, flush=True)
                info["variants"][tag] = render(fd, d, folder / tag, spec, spp, WITNESS)[0]
            info["reference_jobs"] = []
            target = b.exact(fd, d, folder, WITNESS, 1, info["reference_jobs"], "truth", True)[0]
            info["truth_sha"] = b.digest(target)
            b.save(w / "progress.json", rows)
    b.save(
        here / "probes.json",
        {
            "meter": meter,
            "cases": rows,
            "drivers": {n: b.digest(r / n) for n in ["select", "rigid", "transport"]},
        },
    )


if __name__ == "__main__":
    execute()

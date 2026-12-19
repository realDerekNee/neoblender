from common11 import b, old, r
from gpu_guard import master
import json

with master("motion and sampling control") as (fd, meter):
    q = r / "calibration"
    q.mkdir()
    log = {}
    for k in ["washer", "flacon"]:
        log[k], _ = b.run(
            fd, [b.stock, old(k), "240", "135", "8", "raw64", "0", "20", q / k], q / f"{k}.log"
        )
    for k in ["carom", "traffic"]:
        log[k], lines = b.run(
            fd,
            [r / "rigid", old(k), "1920", "1080", "4", "roll", "0", "240", q / k],
            q / f"{k}.log",
            NB_ANIM_TRANSPORT="16,queue1",
            NB_ANIM_SHOT_SPAN="0,3",
            NB_ANIM_TRANSPORT_RIGID="1",
            NB_ANIM_TRANSPORT_TIMINGS="1",
        )
        print(k, log[k], flush=True)
        if not log[k]["code"]:
            rec = json.loads(next(x[10:] for x in lines if x.startswith("transport ")))
            log[k].update({a: rec[a] for a in ["motion", "compensated", "radius", "packet_bytes"]})
b.save(q / "log.json", dict(jobs=log, meter=meter))

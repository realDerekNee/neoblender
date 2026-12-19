from common11 import b, r, old
from gpu_guard import master
import json


def roll(fd, d, folder, n, spec):
    out = folder / "roll.rgba"
    job, lines = b.run(
        fd,
        [r / "transport", d, "1920", "1080", "4", "roll", "0", "240", out],
        folder / "path.log",
        NB_ANIM_TRANSPORT=spec,
        NB_ANIM_SHOT_SPAN=f"0,{n}",
        NB_ANIM_TRANSPORT_RETRY="1",
        NB_ANIM_TRANSPORT_TIMINGS="1",
    )
    for pre, key in [("path_tick", "ticks"), ("slot_retry", "retries")]:
        job[key] = [json.loads(x[len(pre) + 1 :]) for x in lines if x.startswith(pre + " ")]
    done = [t["frame"] for t in job["ticks"] if t["phase"] == "sample" and t["ok"]]
    job.update(
        spec=spec,
        valid=not job["code"]
        and job["result"]["frames"] == n
        and out.stat().st_size == n * b.N
        and done == list(range(min(240, n + int(spec.split(",")[0])))),
    )
    b.save(folder / "path.json", job)
    return job, out


if __name__ == "__main__":
    for k in ["washer", "flacon"]:
        q = r / ("pilot-" + k)
        q.mkdir()
        logs = []
        with master("pilot-" + k) as (fd, meter):
            for spec in ["16,queue1", "10,sail"]:
                t = q / spec
                t.mkdir()
                job, dst = roll(fd, old(k), t, 20, spec)
                print(spec, job["seconds"], job["valid"], flush=True)
                if job["valid"]:
                    b.encode(t, 0, [(dst, j) for j in range(20)])
            for spp in [64, 128, 256]:
                dst = q / f"w{spp}"
                job, lines = b.run(
                    fd,
                    [
                        b.stock,
                        old(k),
                        "1920",
                        "1080",
                        str(spp),
                        "raw64" if spp == 64 else "ref",
                        "16",
                        "1",
                        dst,
                    ],
                    q / f"w{spp}.log",
                )
                logs.append(job)
                print(spp, job["code"], job["seconds"], flush=True)
        b.save(q / "summary.json", dict(logs=logs, meter=meter))

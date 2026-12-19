"""Measured path-ring attempt. Rejection is only used in the separate recovery test."""

import json
from bench import run, N, r

binary = r / "transport"


def ring(fd, d, folder, first, n=20, retry=True, reject=None):
    env = dict(
        NB_ANIM_TRANSPORT="10,sail",
        NB_ANIM_SHOT_SPAN=f"{first},{n}",
        NB_ANIM_TRANSPORT_TIMINGS="1",
        NB_ANIM_TRANSPORT_RETRY=str(int(retry)),
    )
    if reject is not None:
        env["NB_ANIM_TRANSPORT_REJECT"] = str(reject)
    path = folder / f"paths-{first:03}.rgba"
    job, lines = run(
        fd, [binary, d, "1920", "1080", "4", "roll", "0", "240", path], path.with_suffix(".log"), **env
    )

    def records(kind):
        return [json.loads(s[len(kind) + 1 :]) for s in lines if s.startswith(kind + " ")]

    size = path.stat().st_size if path.exists() else 0
    job.update(
        first=first,
        count=n,
        finished=size // N,
        retry=retry,
        injected=reject,
        attempts=records("path_tick"),
        recovered=records("slot_retry"),
    )
    slots = [x["frame"] for x in job["attempts"] if x["phase"] == "sample" and x["ok"]]
    job["valid"] = (
        not job["code"]
        and job["result"]["frames"] == n
        and size == n * N
        and slots == list(range(max(0, first - 10), min(240, first + n + 10)))
    )
    return job, [(path, j) for j in range(size // N)]

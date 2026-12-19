"""Replay identical output indices with and without a rejected F080. No injected job counts as delivery."""

from bench import inputs, r, p, exclusive, pixels, save, digest
from paths import ring, binary
from hashlib import sha256
import numpy as np


def measure(case):
    d, files = inputs("washer")
    folder = r / ("fault-" + case)
    folder.mkdir()
    with exclusive("fault-" + case) as (fd, meter):
        a, frames = ring(fd, d, folder, 60, retry=case != "restart", reject=None if case == "clean" else 80)
        jobs = [a]
        if case == "restart":
            assert a["code"] and len(frames) == 10 and any("test rejection" in s for s in a["errors"])
            b, tail = ring(fd, d, folder, 70, 10, False)
            assert b["valid"]
            jobs.append(b)
            frames.extend(tail)
        else:
            assert a["valid"] and len(a["recovered"]) == int(case == "slot")
        assert len(frames) == 20
    record = dict(
        files=files,
        binary=digest(binary),
        jobs=jobs,
        meter=meter,
        slots=sum(x["phase"] == "sample" for job in jobs for x in job["attempts"]),
        sha=[sha256(pixels(q)).hexdigest() for q in frames],
    )
    return record, frames


if __name__ == "__main__":
    cases = {}
    for case in ("clean", "restart", "slot"):
        row, frames = measure(case)
        if case == "clean":
            base = frames
        delta = [
            np.abs(
                np.frombuffer(pixels(a), np.uint8).astype("i2") - np.frombuffer(pixels(b), np.uint8)
            ).reshape(-1, 4)[:, :3]
            for a, b in zip(frames, base, strict=True)
        ]
        row.update(max_diff=int(np.max(delta)), mae=float(np.mean(delta)))
        del delta
        cases[case] = row
        save(p / "recovery.json", cases)
        print(case, row["meter"]["wall"], row["slots"], row["max_diff"], row["mae"], flush=True)

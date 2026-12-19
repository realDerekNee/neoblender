"""Audit a development false pass, then diagnose transport separately after the blind deliveries."""

from common12 import b, p, r
from single12 import measure
import audit11
import json
import sys

# Exclude every main/extra scoring pair. Include the old single check as an ablation.
times = (5, 45, 89, 111, 156, 205, 234)


def challenge(version, shot="flacon"):
    exe = r / version
    b.stock = exe
    d = r.parent / "r10/flacon" if shot == "flacon" else r / shot
    suffix = version if shot == "flacon" else version + "-" + shot
    root = r / ("sentinel-" + suffix)
    root.mkdir(exist_ok=True)
    rows = {}
    for i in times:
        receipt = root / (str(i) + ".json")
        if receipt.exists():
            rows[i] = b.read(receipt)
            continue
        with measure("diagnose-" + suffix + f"-{i:03}") as (fd, meter):
            folder = root / str(i)
            folder.mkdir()
            out = folder / "candidate.rgba"
            row = rows[i] = {}
            job, lines = b.run(
                fd,
                [exe, d, "1920", "1080", "4", "roll", "0", "240", out],
                folder / "proposal.log",
                NB_ANIM_TRANSPORT="16,queue1",
                NB_ANIM_SHOT_SPAN=f"{i},1",
                NB_ANIM_TRANSPORT_TIMINGS="1",
                NB_ANIM_TRANSPORT_RIGID="1",
                NB_ANIM_TRANSPORT_RETRY="1",
            )
            row["job"] = job
            if job["code"] or out.stat().st_size != b.N:
                row["veto"] = ["incomplete"]
            else:
                report = next(json.loads(x[10:]) for x in lines if x.startswith("transport "))
                assert [x["frame"] for x in report["outputs"]] == [i]
                row["transport"] = report
                audit11.WITNESS = i
                row["veto"] = audit11.witness(fd, d, folder, {i: (out, 0)}, row)
                row["sha"] = b.digest(out)
            print(i, row["veto"], str(row.get("witness"))[:400], flush=True)
        row["meter"] = meter
        b.save(receipt, row)
        b.save(root / "progress.json", rows)
    b.save(p / ("sentinel-" + suffix + ".json"), dict(exe=b.digest(exe), rows=rows))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        challenge(sys.argv[1])
    else:
        from run12 import fixed, keys

        assert b.read(p / "freeze.json") == fixed()
        for k in keys:
            assert (p / (k + "-lock.json")).is_file()
            if not (p / ("sentinel-frozen-" + k + ".json")).exists():
                challenge("frozen", k)

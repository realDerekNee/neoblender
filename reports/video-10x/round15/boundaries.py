"""Descriptive comparison of the two decoded timelines, separate from the reference gate."""

import argparse
import json
from statistics import mean
import subprocess as sp

from closeout import docs, read, shots, write
from overview import table


def verify_types(tag):
    command = [
        "ffprobe", "-v", "error", "-threads", "2", "-select_streams", "v:0",
        "-show_entries", "frame=pict_type,key_frame,best_effort_timestamp_time",
        "-of", "json", docs / (tag + ".mp4"),
    ]
    frames = json.loads(sp.check_output(command))["frames"]
    assert len(frames) == 240
    starts = set(range(0, 240, 20))
    assert {i for i, r in enumerate(frames) if r["key_frame"]} == starts
    assert {i for i, r in enumerate(frames) if r["pict_type"] == "I"} == starts
    assert all(abs(float(r["best_effort_timestamp_time"]) - i / 24) < 1e-5 for i, r in enumerate(frames))
    return frames


def summary(k):
    a, b = verify_types(k + "-64"), verify_types(k)
    film = read(docs / (k + ".json"))
    counts = [v["done"] for j in film["jobs"] if j["finished"]
              for v in j["counters"] if v["kind"] in ("guide", "observed")]
    assert len(counts) == 480
    samples = [(x + y) / (1920 * 1080) for x, y in zip(counts[::2], counts[1::2], strict=True)]
    assert sum(counts) == int(table(k + "-result")[0]["valid_paths"])
    rows = table(k + "-movement")
    assert [int(r["frame"]) for r in rows] == list(range(1, 240))
    rank = {int(r["frame"]): pos for pos, r in enumerate(
        sorted(rows, key=lambda row: float(row["delta"]), reverse=True), 1
    )}
    measured = {int(r["second"]): float(r["ratio"]) for r in table(k + "-paired") if r["region"] == "full"}
    timeline = []
    for row in rows:
        i = int(row["frame"])
        timeline.append(dict(
            scene=k, frame=i, first_in_group=i % 20 == 0, base_type=a[i]["pict_type"],
            new_type=b[i]["pict_type"], actual_spp=samples[i], base_change=float(row["base"]),
            new_change=float(row["new"]), disagreement=float(row["delta"]), rank=rank[i],
            reference_tmae_ratio=measured.get(i, ""),
        ))
    for split in (True, False):
        subset = [x for x in timeline if x["first_in_group"] == split]
        print(k, "boundary" if split else "within", len(subset),
              "top 11", sum(x["rank"] <= 11 for x in subset),
              {h: round(mean(x[h] for x in subset), 5)
               for h in ("base_change", "new_change", "disagreement", "actual_spp")})
    return timeline


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["collect", "verify"])
    write("boundaries.csv", [row for key in shots for row in summary(key)], ap.parse_args().action)

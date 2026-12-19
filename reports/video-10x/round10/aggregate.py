"""Rebuild a compact film index and the complete lock log including the separate regression retry."""

from grade10 import p, read, g, new, reg, table, check_lock
import sys


def collect(verify):
    ranges = []
    rows = []
    for key in new + reg:
        for name in (key, key + "-64"):
            ranges.extend(read(name + ".json")["locks"])
        if key in new:
            ranges.extend(x["meter"] for x in read(key + "-ref256.json"))
        (stats,) = table(p / (key + "-result.csv"))
        q = table(p / (key + "-quality.csv"))
        metrics = {}
        for entry in q:
            for field in ("roi",) if entry["group"] == "gate" else ("psnr", "ssim", "tmae"):
                metrics["_".join([entry["group"], entry["method"], field])] = entry[field]
        rows.append(dict(**stats, **metrics))
    ranges.extend(x["meter"] for x in read("recovery.json").values())
    ranges.extend(read("washer-retry.json")["locks"])
    ranges.sort(key=lambda x: x["begin"])
    for x in ranges:
        check_lock(x)
    assert len(ranges) == 196 and all(x["end"] <= y["begin"] for x, y in zip(ranges, ranges[1:]))
    g.store("locks.csv", ranges, verify)
    g.store("delivery.csv", rows, verify)
    print(len(rows), "films,", len(ranges), "non-overlapping intervals")


if __name__ == "__main__":
    collect("--verify" in sys.argv)

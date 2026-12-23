"""For each Cycles quality target choose the fastest passing warm configuration in each tested grid."""

from score import root, score
import csv


def choose(rows, spec, labels):
    ok = [
        r
        for r in rows
        if r["tag"] in labels
        and (r["warm"] or 0) > 0
        and all(r[k] >= spec[k] for k in ("psnr", "detail", "ssim"))
    ]
    if ok:
        return min(ok, key=lambda r: r["warm"])


def compare(scenes, tags):
    data = list(score(scenes, tags))
    for scene in scenes:
        rows = [r for r in data if r["scene"] == scene]
        for count in [16, 64]:
            spec = next(r for r in rows if r["tag"] == "cy1" and r["spp"] == count)
            cy = choose(rows, spec, ["cy0", "cy1"])
            best = choose(rows, spec, [tag for tag in tags if not tag.startswith(("cy", "base"))])
            base = choose(rows, spec, ["base", "baseden"])
            row = dict(scene=scene, gate=count)
            for key, r in [("cy", cy), ("nb", best), ("base", base)]:
                for k in ("tag", "spp", "warm", "psnr", "ssim", "detail", "outliers"):
                    row[f"{key}_{k}"] = r[k] if r else ""
            row["ratio"] = round(cy["warm"] / best["warm"], 2) if best else ""
            print(scene, count, cy["warm"], best, row["ratio"])
            yield row


if __name__ == "__main__":
    import sys

    rows = list(compare(sys.argv[1].split(","), sys.argv[2].split(",")))
    with (root / "gate.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

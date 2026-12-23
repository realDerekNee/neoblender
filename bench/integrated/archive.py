"""Diagnostic only. Rescore earlier images without carrying their times into the integrated score."""

import csv
import sys

from locked import REPORT, ROOT
from stills import BASE, SCENES, SEEDS

sys.path.insert(0, str(ROOT / "bench/core"))
from product_score import Ref, gate, rows_of


def main(out):
    data = []
    for s in SCENES:
        target = next(
            t
            for t in rows_of(REPORT / "core/round13/classic.csv")
            if t["scene"] == s and t["setting"] == "nb_auto" and t["spp"] == "128"
        )
        ref = Ref(BASE / f"ref/{s}_cycles_8192spp.png")
        for seed in SEEDS:
            r = next(
                row
                for row in rows_of(REPORT / "core/round36/shared.csv")
                if row["scene"] == s and int(row["seed"]) == seed
            )
            path = REPORT / f"core/round36/{s}_shared{seed}/{s}_160spp.png"
            m = ref.measure(path)
            d = dict(
                scene=s,
                seed=seed,
                own_psnr=r["psnr"],
                own_ssim=r["ssim"],
                own_edge=r["edge_db"],
                **m,
                min_psnr=target["psnr"],
                min_ssim=target["ssim"],
                min_edge=target["edge_db"],
                ok=gate(m, target),
            )
            print(s, seed, m, d["ok"], flush=True)
            data.append(d)
    with out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)


if __name__ == "__main__":
    main(REPORT / "integrated" / sys.argv[1] / "archive.csv")

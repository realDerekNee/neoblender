"""Secondary display checks at the exact six timed Cycles targets, no interpolation."""

import sys
from pathlib import Path

from eq6_compare import TITLES, candidates, fastest, load
from paired_pacing import save
from product_score import Ref, gate


def main(root):
    out = root / "core/round65"
    a, b = [load(root / "round1" / tag / "results.json") for tag in ("eq6", "eq6c")]
    allpoints = []
    passes = []
    for scene in TITLES:
        neo = Ref(a[scene]["nbref"]["png"])
        cy = Ref(a[scene]["ref"]["png"])

        def measure(path, source, kind, cy=cy, neo=neo, scene=scene):
            data = []
            for tag, p in candidates(source, kind):
                ref = cy if kind == "cyc_" else neo
                q = ref.measure(p["png"])
                assert abs(p["psnr_own"] - q["psnr"]) < 0.00051
                data.append(
                    dict(
                        scene=scene,
                        path=path,
                        cfg=tag,
                        spp=p["spp"],
                        time_ms=p["warm_ms"],
                        trace=p.get("trace_ms", ""),
                        denoise=p.get("denoise_ms", ""),
                        **q,
                    )
                )
            allpoints.extend(data)
            return data

        target = measure("cycles", a[scene], "cyc_")
        old = measure("old", b[scene], "nb_")
        new = measure("core", a[scene], "nb_")
        for row in a[scene]["tiers"]:
            cfg, actual = fastest(a[scene], "cyc_", row["target"])
            (threshold,) = [
                r for r in target if r["cfg"] == cfg and r["spp"] == actual["spp"]
            ]
            for options in (old, new):
                selected = sorted(
                    (r for r in options if gate(r, threshold)),
                    key=lambda x: x["time_ms"],
                )
                p = selected[0] if selected else {}
                passes.append(
                    dict(
                        scene=scene,
                        tier=row["tier"],
                        path=options[0]["path"],
                        cy_cfg=cfg,
                        cy_spp=actual["spp"],
                        cy_psnr=threshold["psnr"],
                        cy_ssim=threshold["ssim"],
                        cy_edge=threshold["edge_db"],
                        cy_outliers=threshold["outliers"],
                        n=len(selected),
                        **{
                            key: p.get(key, "")
                            for key in (
                                "cfg",
                                "spp",
                                "time_ms",
                                "psnr",
                                "ssim",
                                "edge_db",
                                "outliers",
                            )
                        },
                    )
                )
        print(scene, len(old) + len(new) + len(target), "points recomputed", flush=True)
    save(out / "curve.csv", allpoints)
    save(out / "detail.csv", passes)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

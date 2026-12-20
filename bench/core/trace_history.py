"""Re-score archived results only. The speaker fallback belongs to classic."""

import sys
from pathlib import Path

from eq6_compare import candidates, digest, fastest, load
from paired_pacing import save
from product_score import Ref, gate
from trace_breakdown import SAFE, SMALL


def main(root):
    d = root / "round66"
    d.mkdir(exist_ok=True)
    studio = root.parent / "round1"
    core = load(studio / "eq6/results.json")
    old = load(studio / "eq6c/results.json")
    rows = []
    ranked = []
    for scene in (*SAFE, SMALL):
        now = core[scene]
        before = old[scene]
        for k in ["ref", "nbref"]:
            assert digest(Path(now[k]["png"])) == digest(Path(before[k]["png"]))
        if scene == SMALL:
            assert (
                now["fallback"].startswith("classic")
                and now["nb_quality"] == before["nb_quality"]
            )
        (tier,) = [x for x in now["tiers"] if x["tier"] == 128]
        cfg, cy = fastest(now, "cyc_", tier["target"])
        target = Ref(now["ref"]["png"]).measure(cy["png"])
        assert abs(target["psnr"] - cy["psnr_own"]) < 0.00051
        neo = Ref(now["nbref"]["png"])
        for name, source in [("cycles", now), ("classic", before), ("core", now)]:
            if name == "core" and "fallback" in source:
                continue
            for variant, p in (
                [(cfg, cy)] if name == "cycles" else candidates(source, "nb_")
            ):
                if name == "cycles":
                    q = target
                elif scene in SAFE and (
                    variant != "nb_quality" or p["spp"] not in [32, 64, 128]
                ):
                    continue
                else:
                    q = neo.measure(p["png"])
                assert abs(q["psnr"] - p["psnr_own"]) < 0.00051
                rows.append(
                    dict(
                        scene=scene,
                        engine=name,
                        config=variant,
                        spp=p["spp"],
                        ms=p["warm_ms"],
                        trace=p.get("trace_ms", ""),
                        denoise=p.get("denoise_ms", ""),
                        **q,
                        pass4=gate(q, target),
                        png=p["png"],
                        sha256=digest(Path(p["png"])),
                    )
                )
        matched = [
            x
            for x in rows
            if x["scene"] == scene and x["pass4"] and x["engine"] == "classic"
        ]
        if scene == SMALL and matched:
            ranked.append(min(matched, key=lambda x: x["ms"]))
    save(d / "history.csv", rows)
    for p in rows:
        if (
            p["engine"] == "cycles"
            or p["config"] == "nb_quality"
            and p["spp"] in [64, 128]
            or p in ranked
        ):
            print(
                p["scene"],
                p["engine"],
                p["config"],
                p["spp"],
                round(p["ms"], 2),
                p["psnr"],
                p["ssim"],
                p["edge_db"],
                p["outliers"],
                p["pass4"],
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

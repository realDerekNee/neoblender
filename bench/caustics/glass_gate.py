"""Apply the original two-Cycles water gate, including every low-pass and tail check."""

import json

from transport_score import csvfile, independent, load, out, score

checks = (
    "PSNR",
    "SSIM",
    "edge",
    "subject",
    "secondary",
    "filtered",
    "table_lp",
    "glass_lp",
    "streak_lp",
    "table_p99",
    "glass_p99",
)


def measure():
    reference = score(load(independent / "ref.png"))
    checksums = []

    def check(tag, seed, p, ms=""):
        s = score(load(p))
        misses = [k for k in checks if k.endswith("_p99") and s[k] > reference[k]]
        misses.extend(k for k in checks if not k.endswith("_p99") and s[k] < reference[k])
        checksums.append(
            {
                "tag": tag,
                "seed": seed,
                "pass": len(checks) - len(misses),
                "misses": " ".join(misses),
                "warm_ms": ms,
                **{k: s[k] for k in checks},
            }
        )
        print(tag, seed, checksums[-1]["pass"], s["glass_p99"], s["table_p99"], misses)

    check("independent", 8107, independent / "ref.png")
    for seed in [42, 171, 353]:
        for tag in (
            f"cascade.vmap13.f.k32768.s5.n704.j1.h5-3072-{seed}",
            f"cascade.f.k32768.s5.n704.j1.h5-3072-{seed}",
        ):
            f = out / "transport" / tag / "water" / "water_3072spp.png"
            if f.is_file():
                check("704", seed, f)
                break
    for info in sorted((out / "glass/640/water").glob("*/results.json")):
        for r in json.loads(info.read_text()):
            if r["spp"] == 3072:
                check(r["tag"], r["seed"], r["png"], r.get("warm_ms") or "")
    csvfile(out / "glass/edge/gate.csv", checksums)


if __name__ == "__main__":
    measure()

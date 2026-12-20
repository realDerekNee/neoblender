"""Isolate zero-contribution exits in a private copy of the physical wavefront shader."""

import hashlib
import json
import os
import sys
from pathlib import Path

import metal_batch as mb

REV = "6e36b9f"
BIN = Path(f"target/single/physics-{REV}/core_bench").resolve()
ORDER = (0, 1, 2, 3, 3, 2, 1, 0)
FLAGS = {
    "NB_RENDER_CORE": "1",
    "NB_PHYSICS_REFERENCE": "1",
    "NB_WAVEFRONT": "1",
    "NB_CORE_LAYER_MEAN": "1",
    "NB_CORE_LOBES": "2",
    "RAYON_NUM_THREADS": "4",
}


def patch(lib):
    p = lib / "src/metal_pt.rs"
    s = p.read_text()
    define = r"#define NB_FIXED_REF {}\n{SRC}"
    arg = "u8::from(fixed_reference_enabled()),"
    assert s.count(define) == s.count(arg) == 1
    s = s.replace(define, r"#define NB_FIXED_REF {}\n#define TEST_REJECT {}\n{SRC}")
    s = s.replace(
        arg,
        arg
        + '\n            std::env::var("TEST_REJECT").unwrap().parse::<u32>().unwrap(),',
    )
    p.write_text(s)
    p = lib / "src/metal_pt.metal"
    s = p.read_text()
    start = s.index("kernel void wf_shade(")
    first = s.index("            float3 base = m.base.xyz;", start)
    old = s.index("            if (terminate_next) break;", first)
    after = s.index("            if (cl.n == 0)", old)
    roulette = s[old:after]
    assert roulette.count("next1(s)") == 1 and "if (bounce > 1u)" in roulette
    # Only move termination after transparency handling and only when this
    # vertex cannot contribute emission, a raster term or a guide sample.
    # No new random numbers and no change to the continuation weights.
    early = (
        """
#if TEST_REJECT & 1
            bool early = !aov_open && !FC_HAS_RASTER && is_zero(m.emis.xyz);
            if (early) {
"""
        + roulette
        + """
            }
#endif
"""
    )
    late = (
        "#if TEST_REJECT & 1\n            if (!early)\n#endif\n            {\n"
        + roulette
        + "            }\n"
    )
    s = s[:first] + early + s[first:old] + late + s[after:]
    target = "        float2 factors = fixed_exit_factors(c, wo);"
    assert s.count(target) == 1
    # No reflected lobe can contribute to a transmitted direction.
    # The multiple-scattering residual is also reflection-only.
    s = s.replace(
        target,
        """#if TEST_REJECT & 2
        if (geo_trans) {
            if (!FC_HAS_TRANSMISSION || c.lobes[K_GLASS].sw <= 0.f) return float4(0);
            add_fixed_ref<K_GLASS>(c, wi, wo, true, exit_layer(c, K_GLASS, wo), f, pdf);
            return float4(f, c.sw_sum > 0.f ? pdf / c.sw_sum : 0.f);
        }
#endif
"""
        + target,
    )
    p.write_text(s)


def worker(d):
    mb.locked()
    cfg = json.loads((d / "config.json").read_text())
    assert cfg == config(d)
    cases = json.loads((d / "inputs.json").read_text())["cases"]
    assert len(cases) == 72
    for i, variant in enumerate(ORDER):
        dest = d / f"run{i}"
        dest.mkdir()
        log = mb.run_child(
            [str(BIN), str(d / "inputs.json"), str(dest), "metal"],
            dict(os.environ, **FLAGS, TEST_REJECT=str(variant)),
            dest / "metal.log",
        )
        records = [
            json.loads(line) for line in log.splitlines() if line.startswith("{")
        ]
        actual = {r["name"]: r for r in records}
        assert len(records) == len(cases) and set(cases) == set(actual)
        for k, r in actual.items():
            assert (r["device"], r["denoiser"], r["spp"], r["seed"]) == (
                "metal",
                "none",
                cases[k]["spp"],
                cases[k]["seed"],
            )
            assert r["trace_ms"] > 0
        (dest / "actual.json").write_text(json.dumps(actual, indent=2))
        print(i, variant, len(actual), flush=True)
    mb.locked()


def config(d):
    return {
        "source": REV,
        "order": list(ORDER),
        "env": FLAGS,
        "sha256": hashlib.sha256(BIN.read_bytes()).hexdigest(),
        "inputs": hashlib.sha256((d / "inputs.json").read_bytes()).hexdigest(),
    }


def main():
    root = Path(sys.argv[1]).resolve()
    d = root / "round63"
    if sys.argv[2] == "build":
        from physics_check import build

        build(REV, trace=True, modify=patch)
    elif sys.argv[2] == "run":
        d.mkdir()
        (d / "inputs.json").write_bytes((root / "round59/inputs.json").read_bytes())
        (d / "config.json").write_text(json.dumps(config(d), indent=2))
        mb.batch(d, str(root), "worker")
    elif sys.argv[2] == "worker":
        worker(d)
    elif sys.argv[2] == "score":
        score(d)
    else:
        raise ValueError(sys.argv[2])


def score(d):
    from statistics import median

    import numpy as np
    from paired_pacing import save
    from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
    from product_linear import load, tile

    assert (
        load(d / "config.json") == config(d)
        and 0 < load(d / "lease.json")["seconds"] < 600
    )
    cases = load(d / "inputs.json")["cases"]
    before = d.parent / "round60/replay/probe-0-c64f907f1cf2"
    assert (d / "inputs.json").read_bytes() == (
        d.parent / "round59/inputs.json"
    ).read_bytes()
    actual = [load(d / f"run{j}" / "actual.json") for j in range(len(ORDER))]

    def pixels(folder, k):
        c = cases[k]
        a = np.fromfile(folder / (k + ".f32"), "<f4").reshape(c["h"], c["w"], 3)
        assert np.isfinite(a).all()
        return a.astype(float)

    runs = []
    for k in cases:
        ref = pixels(d / "run0", k)
        for i, variant in enumerate(ORDER):
            x = pixels(d / f"run{i}", k)
            change = abs(x - ref)
            runs.append(
                {
                    "key": k,
                    "run": i,
                    "variant": variant,
                    "trace_ms": actual[i][k]["trace_ms"],
                    "n_changed": int(np.count_nonzero(change)),
                    "max_delta": float(change.max()),
                    "nrmse_pct": 100
                    * np.sqrt(np.mean(change**2) / max(1.0e-18, np.mean(ref**2))),
                    "max_vs_r2": float(abs(x - pixels(before, k)).max())
                    if (before / (k + ".f32")).exists()
                    else "",
                }
            )
    save(d / "raw.csv", runs)
    out = []
    for k, title in enumerate(["介质", "清漆", "混合", "变粗糙度", "无涂层"]):
        t = [
            median(timed[f"m{k}_{x}"]["trace_ms"] for x in (1, 2, 3))
            for timed in actual
        ]
        for variant in (0, 1, 2, 3):
            f, b = t[variant], t[-1 - variant]
            out.append(
                {
                    "scene": title,
                    "variant": variant,
                    "forward_ms": f,
                    "reverse_ms": b,
                    "ms": (f + b) / 2,
                    "forward_pct": 100 * (f / t[0] - 1),
                    "reverse_pct": 100 * (b / t[-1] - 1),
                    "change_pct": 100 * ((f + b) / (t[0] + t[-1]) - 1),
                }
            )
    save(d / "speed.csv", out)
    panel, _, text = canvas(1760, 1430)
    text(45, 56, "着色    /    提前排除无贡献的计算", 40, FG, True)
    text(1710, 56, "192 × 128    ·    32 spp    ·    Metal", 22, MINT, True, "rm")
    text(
        46,
        118,
        "前三次热运行的追踪时间取中位数，两次相反顺序求均值。正数表示更慢。最右为同时开启两项与原版的绝对差。",
        23,
        SOFT,
    )
    for j, title in enumerate(
        ["固定槽位", "提前终止判断", "只算透射项", "同时开启", "绝对差 × 100"]
    ):
        text(330 + j * 315, 183, title, 23, FG, True, "mm")
    for k in range(5):
        y = 224 + 232 * k
        ims = [pixels(d / f"run{i}", f"m{k}_1") for i in range(4)]
        text(40, y + 87, out[4 * k]["scene"], 22, FG, True)
        for j, frame in enumerate(ims + [abs(ims[3] - ims[0]) * 100]):
            x = 330 + 315 * j
            panel.paste(tile(frame, 270, 180), (x - 135, y))
            if j < 4:
                item = out[4 * k + j]
                v = item["change_pct"]
                text(
                    x,
                    y + 207,
                    f"{item['ms']:.2f} ms" + (f"   {v:+.1f}%" if j else ""),
                    22,
                    (MINT if v < 0 else GOLD) if j else SOFT,
                    True,
                    "mm",
                )
    panel.save(d / "compare.png")
    for variant in range(4):
        rows = [r for r in runs if r["variant"] == variant]
        print(
            variant,
            "exact",
            sum(r["n_changed"] == 0 for r in rows),
            "/",
            len(rows),
            "worst",
            max(r["nrmse_pct"] for r in rows),
        )
    print("peak vs R2", max(r["max_vs_r2"] for r in runs if r["max_vs_r2"] != ""))


if __name__ == "__main__":
    main()

"""Optional Metal specialization for a disposable physical probe.

The base binary and cached variant share one source revision. The
experiment samples no new random dimensions, changes no thresholds and
does not reuse results between vertices, paths, or frames.
"""

import json
import os
import sys
from pathlib import Path
from statistics import median

import metal_batch as mb
import numpy as np
from physics_r2_report import FG, MINT, SOFT, canvas
from product_linear import tile
from score import csvout

REV = "2c3152e"
BINARY = Path(f"target/single/physics-{REV}/core_bench").resolve()


def patch(lib):
    p = lib / "src/metal_pt.metal"
    s = p.read_text()
    s = s.replace(
        "#ifndef NB_FIXED_REF",
        "#ifndef NB_SAVE_LOSS\n#define NB_SAVE_LOSS 0\n#endif\n#ifndef NB_FIXED_REF",
        1,
    )
    begin = s.index("inline float2 residual_energy(")
    stop = s.index("inline float exit_layer(", begin)
    func = s[begin:stop]
    s = s[:begin] + s[stop:]
    s = s.replace(
        "float3 tint; float3 weight; };",
        """float3 tint; float3 weight;
#if NB_SAVE_LOSS
    float2 incoming;
#endif
};""",
        1,
    )
    assert s.count("push_lobe(c, l, ") == 5
    s = s.replace(
        "inline void push_lobe(thread Closure &c, Lobe l, ",
        "#if NB_REF\n"
        + func
        + "#endif\ninline void push_lobe(thread Closure &c, Lobe l, float3 wi, ",
        1,
    )
    s = s.replace("push_lobe(c, l, ", "push_lobe(c, l, wi, ")
    s = s.replace(
        "        if (FC_FIXED_LOBES) c.lobes[l.kind] = l;",
        """#if NB_SAVE_LOSS
        l.incoming = residual_energy(c.tab, l, max(dot(l.n, wi), 0.f));
#endif
        if (FC_FIXED_LOBES) c.lobes[l.kind] = l;""",
        1,
    )
    s = s.replace(
        "    float2 loss = residual_energy(c.tab, l, max(dot(l.n, wi), 0.f));",
        """#if NB_SAVE_LOSS
    float2 loss = l.incoming;
#else
    float2 loss = residual_energy(c.tab, l, max(dot(l.n, wi), 0.f));
#endif""",
    )
    s = s.replace(
        "    float prob = min(residual_energy(c.tab, l, max(dot(l.n, wi), 0.f)).x, 0.9f);",
        """#if NB_SAVE_LOSS
    float prob = min(l.incoming.x, 0.9f);
#else
    float prob = min(residual_energy(c.tab, l, max(dot(l.n, wi), 0.f)).x, 0.9f);
#endif""",
    )
    assert s.count("l.incoming") == 3 and s.count("#if NB_SAVE_LOSS") == 4
    s = s.replace("Lobe l; l.kind = ", "Lobe l{}; l.kind = ")
    p.write_text(s)
    p = lib / "src/metal_pt.rs"
    s = p.read_text()
    old = "u8::from(fixed_reference_enabled()),"
    assert s.count(old) == 1
    s = s.replace(
        r"#define NB_FIXED_REF {}\n{SRC}",
        r"#define NB_FIXED_REF {}\n#define NB_SAVE_LOSS {}\n{SRC}",
    )
    assert "NB_SAVE_LOSS" in s
    p.write_text(
        s.replace(
            old,
            old
            + '\n            u8::from(fixed_reference_enabled() && std::env::var("TEST_CACHE_LOSS").as_deref()==Ok("1")),',
        )
    )


ORDER = (("a0", "0"), ("b0", "1"), ("b1", "1"), ("a1", "0"))


def worker(d):
    mb.locked()
    cases = json.loads((d / "inputs.json").read_text())["cases"]
    assert len(cases) == 72
    for tag, cache in ORDER:
        dest = d / tag
        dest.mkdir(exist_ok=True)
        cfg = {
            "NB_RENDER_CORE": "1",
            "NB_WAVEFRONT": "1",
            "NB_PHYSICS_REFERENCE": "1",
            "NB_CORE_LAYER_MEAN": "1",
            "NB_CORE_LOBES": "2",
            "TEST_CACHE_LOSS": cache,
            "RAYON_NUM_THREADS": "5",
        }
        (dest / "settings.json").write_text(json.dumps(cfg, indent=2))
        rows = mb.run_child(
            [str(BINARY), str(d / "inputs.json"), str(dest), "metal"],
            {**os.environ, **cfg},
            dest / "run.log",
        )
        actual = {
            x["name"]: x
            for x in map(
                json.loads, filter(lambda v: v.startswith("{"), rows.splitlines())
            )
        }
        assert set(actual) == set(cases)
        assert all(
            x["device"] == "metal"
            and x["denoiser"] == "none"
            and x["seed"] == cases[k]["seed"]
            and x["spp"] == cases[k]["spp"]
            and x["trace_ms"] > 0
            for k, x in actual.items()
        )
        (dest / "actual.json").write_text(json.dumps(actual, indent=2))
        print(tag, len(actual), flush=True)


def analyze(d):
    assert 0 < json.loads((d / "lease.json").read_text())["seconds"] < 600
    cases = json.loads((d / "inputs.json").read_text())["cases"]
    times = {tag: json.loads((d / tag / "actual.json").read_text()) for tag, _ in ORDER}
    repo = d.parent / "round58/replay/probe-0-2c3152e2dca5"

    def rgb(tag, k):
        src = repo if tag == "ref" else d / tag
        data = np.fromfile(src / (k + ".f32"), "<f4").reshape(
            cases[k]["h"], cases[k]["w"], 3
        )
        assert np.isfinite(data).all()
        return data.astype(float)

    data = []
    for k in cases:
        ref = rgb("a0", k)
        for tag, _ in ORDER:
            current = rgb(tag, k)
            diff = abs(current - ref)
            data.append(
                {
                    "case": k,
                    "run": tag,
                    "trace_ms": times[tag][k]["trace_ms"],
                    "changed": np.count_nonzero(diff),
                    "max_abs": diff.max(),
                    "nrmse_pct": 100
                    * np.sqrt(np.mean(diff * diff) / max(np.mean(ref * ref), 1e-18)),
                    "max_vs_replay": abs(current - rgb("ref", k)).max()
                    if (repo / (k + ".f32")).exists()
                    else "",
                }
            )
    csvout(d / "raw.csv", data)
    rows = []
    for i, name in enumerate(("介质", "清漆", "混合", "变粗糙度", "无涂层对照")):
        stats = {
            tag: median(m[f"m{i}_{n}"]["trace_ms"] for n in (1, 2, 3))
            for tag, m in times.items()
        }
        baseline = (stats["a0"] + stats["a1"]) / 2
        saved = (stats["b0"] + stats["b1"]) / 2
        rows.append(
            {
                "label": name,
                **stats,
                "baseline_ms": baseline,
                "cache_ms": saved,
                "reduced_pct": 100 * (1 - saved / baseline),
            }
        )
    csvout(d / "speed.csv", rows)
    print(
        "raw panels",
        len(data),
        "identical",
        sum(row["changed"] == 0 for row in data),
        "max error",
        max(r["max_abs"] for r in data),
    )
    panel, _, text = canvas(1580, 1320)
    text(38, 58, "着色    /    复用入射方向的能量查询", 38, FG, True)
    text(
        39,
        116,
        "同一入射方向下共享查表值。固定画幅 192 × 128，32 spp。各取两批的中位数均值。只计追踪。",
        23,
        SOFT,
    )
    for x, title in [
        (401, "原本的固定槽位"),
        (726, "复用入射项"),
        (1051, "线性绝对差 × 100"),
        (1377, "追踪耗时变化"),
    ]:
        text(x, 178, title, 22, MINT, True, "mm")
    for i, row in enumerate(rows):
        key = f"m{i}_1"
        a, b = rgb("a0", key), rgb("b0", key)
        y = 304 + i * 214
        text(40, y, row["label"], 23, FG, True)
        for j, pixels in enumerate([a, b, abs(a - b) * 100]):
            panel.paste(tile(pixels, 288, 192), ([257, 582, 907][j], y - 96))
        text(
            1377,
            y - 20,
            f"{row['baseline_ms']:.2f} → {row['cache_ms']:.2f} ms",
            23,
            FG,
            True,
            "mm",
        )
        text(1377, y + 25, f"{-row['reduced_pct']:+.1f}%", 24, SOFT, True, "mm")
    text(
        42,
        1281,
        "图像采用相同的 x/(1+x) 后转 sRGB。线性数值按未压缩原图逐像素比较。",
        21,
        SOFT,
    )
    panel.save(d / "compare.png")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    d = root / "round59"
    d.mkdir(exist_ok=True)
    if sys.argv[2] == "build":
        from physics_check import build

        build(REV, trace=True, modify=patch)
    elif sys.argv[2] == "prepare":
        assert BINARY.exists() and not (d / "lease.json").exists()
        (d / "inputs.json").write_bytes((root / "round55/inputs.json").read_bytes())
    elif sys.argv[2] == "worker":
        worker(d)
    elif sys.argv[2] == "run":
        mb.batch(d, str(root), "worker")
    elif sys.argv[2] == "score":
        analyze(d)
    else:
        raise ValueError(sys.argv[2])

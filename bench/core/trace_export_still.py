"""Export measured still settings and a plain Python verifier for each independent batch."""

import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from trace_portable import SEEDS, errors, extract, key, replay, rows


def package(root, n):
    assert n in (99, 102, 104, 105, 107, 109, 112, 113)
    d = root / f"round{n}"
    extract(d, n)
    replay(d, n)
    manifest = json.loads((d / "batch.json").read_bytes())
    moments = json.loads((d / "moments.json").read_bytes())
    primary = manifest.get("primary", "ref48")
    entries = []
    for row in rows(d, "speed.csv"):
        if row["mode"] != primary:
            continue
        opts = []
        for seed in SEEDS[n]:
            run = json.loads((d / (key(row) + f"_{seed}") / "plan.json").read_bytes())
            opt = {
                k: v
                for k, v in run["flags"].items()
                if (k.startswith("NB_") or k == "RAYON_NUM_THREADS")
                and k not in {"NB_DEBUG", "NB_OIDN_DEBUG", "NB_CORE_CLOCK"}
            }
            assert (
                opt["NB_PHYSICS_REFERENCE"]
                == opt["NB_RENDER_CORE"]
                == opt["NB_CORE_PACED"]
                == "1"
            )
            opts.append((opt, run["input"]))
        assert all(v == opts[0] for v in opts)
        env, shot = opts[0]
        check = [errors(v) for v in moments[key(row)]["cross"].values()]
        entries.append(
            {
                "scene": row["scene"],
                "scene_sha256": shot,
                "mode": row["mode"],
                "role": "one_shot_glass_record_only" if n in (99, 109) else "primary",
                "spp": int(row["spp"]),
                "width": 1280,
                "height": 720,
                "denoise": True,
                "glossy": int(row["glossy"]),
                "environment": env,
                "threads": int(env["RAYON_NUM_THREADS"]),
                "seeds": SEEDS[n],
                "linear_worst_pct": float(row["worst_pct"]),
                "energy_worst_pct": float(row["worst_bias_pct"]),
                "cross_within": sum(abs(e) <= 2 and q <= 6 for e, q in check),
                "cross_linear_worst_pct": max(q for e, q in check),
                "cross_energy_worst_pct": max(abs(e) for e, q in check),
                "price_qualified": row["qualified"] == "True",
                "ms": float(row["ms"]),
                "cycles_ms": float(row["cy_ms"]),
                "cycles_speed": float(row["speed"]) if row["speed"] else None,
            }
        )
    assert len(entries) == 1
    profile = {"revision": manifest["snapshot"], "opt_in": True, "selected": entries}
    (d / "profiles.json").write_text(json.dumps(profile, indent=2) + "\n")
    with ZipFile(d / "replay.zip", "w", ZIP_DEFLATED, compresslevel=5) as z:
        z.write(Path(__file__).with_name("trace_portable.py"), "trace_portable.py")
        z.writestr(
            "README.md",
            f"""# 第 {n} 轮离线交叉核对

解压后运行 `python3 trace_portable.py round{n}`，Python 3.10 以上，只需标准库。

逐张和双种子均值图的线性误差由 HDR 总和、平方差和参考平方和复算。核对三颗与 Cycles 交叉的九种配对。包里包含标量与原图哈希，未收录整幅浮点图。时间从逐帧回执中重算，检查设备、钳制、光泽、降噪、漂移及触限。第 99、109 轮另含逐像素暗区线性 RGB 和原始参考，按同一坐标复算后处理偏差。

{("第 105 轮再从线性图统计量复算 18 张手机对 15 张同设置 Cycles 成片的 270 组误差，并核对当轮九次热帧的达标数。交叉检验不改变计时结果。" if n == 105 else "")}
只做离线验算，无需访问 GPU。profiles.json 只记录实测设置。共享桌面上不要重跑旧故障批次或重复提交玻璃下限 48。
""",
        )
        for f in [
            "PLAN.md",
            "robust.csv" if n >= 107 else "TABLE.md",
            "moments.json",
            "speed.csv",
            "seed.csv",
            "hot.csv" if n >= 107 else "pacing.csv",
            "counters.csv",
            "profiles.json",
            "evidence.zip",
        ] + {
            99: ["crops.npz", "flux.csv", "commands.csv"],
            105: ["cross.csv", "robust.csv"],
            109: ["cross.csv", "crops.npz", "flux.csv", "commands.csv"],
        }.get(n, []):
            z.write(d / f, d.name + "/" + f)
    print(
        "Cross max NRMSE",
        entries[0]["cross_linear_worst_pct"],
        "energy",
        entries[0]["cross_energy_worst_pct"],
    )


if __name__ == "__main__":
    for n in sys.argv[2:]:
        package(Path(sys.argv[1]), int(n))

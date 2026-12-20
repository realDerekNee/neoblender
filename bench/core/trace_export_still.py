"""Export measured still settings and a plain Python verifier for each independent batch."""

import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from trace_portable import SEEDS, errors, extract, key, replay, rows


def package(root, n):
    assert n in (
        99,
        102,
        104,
        105,
        107,
        109,
        112,
        113,
        114,
        115,
        116,
        117,
        118,
        119,
        120,
        121,
        122,
        123,
        124,
        125,
        128,
        129,
        130,
        131,
        132,
        133,
        134,
        135,
        137,
        138,
        139,
        140,
        142,
        143,
        144,
        145,
    )
    d = root / f"round{n}"
    extract(d, n)
    if n == 113:
        from trace_confirm_six import verify

        verify(root)
    else:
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
        approved = (
            row["qualified"] == "True"
            and len(check) == 9
            and all(abs(e) <= 2 and q <= 6 for e, q in check)
        )
        extra = {}
        if n in (122, 128, 132, 140):
            crop = rows(d, "cross.csv")
            assert len(crop) == 3
            extra["dark_worst_pct"] = max(
                abs(float(u[f"vs_{s}"])) for u in crop for s in [8311, 15493, 23887]
            )
            extra["post_raw_worst_pct"] = max(
                abs(float(u["post_raw_pct"])) for u in crop
            )
            approved &= extra["dark_worst_pct"] <= 2
        entries.append(
            {
                "scene": row["scene"],
                "scene_sha256": shot,
                "mode": row["mode"],
                "role": "one_shot_glass_record_only"
                if n in (99, 109, 122, 128, 132, 140)
                else "primary",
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
                "price_qualified": approved and "cycles_baseline" not in manifest,
                "quality_passed": approved,
                "cycles_same_lease": "cycles_baseline" not in manifest,
                **extra,
                "ms": float(row["ms"]),
                "cycles_ms": float(row["cy_ms"]),
                "cycles_speed": float(row["speed"])
                if row["speed"] and approved and "cycles_baseline" not in manifest
                else None,
            }
        )
    assert len(entries) == 1
    profile = {"revision": manifest["snapshot"], "opt_in": True, "selected": entries}
    if "cycles_baseline" in manifest:
        profile["cycles_baseline"] = manifest["cycles_baseline"]
    (d / "profiles.json").write_text(json.dumps(profile, indent=2) + "\n")
    with ZipFile(d / "replay.zip", "w", ZIP_DEFLATED, compresslevel=5) as z:
        z.write(Path(__file__).with_name("trace_portable.py"), "trace_portable.py")
        z.writestr(
            "README.md",
            f"""# 第 {n} 轮离线交叉核对

解压后运行 `python3 trace_portable.py round{n}`，Python 3.10 以上，只需标准库。

逐张和双种子均值图的线性误差由 HDR 总和、平方差和参考平方和复算。核对三颗与 Cycles 交叉的九种配对。包里包含标量与原图哈希，未收录整幅浮点图。时间从逐帧回执中重算，检查设备、钳制、光泽、降噪、漂移及触限。香水复核包另含逐像素暗区线性 RGB 和原始参考，按同一坐标复算后处理偏差。

{("第 105 轮再从线性图统计量复算 18 张手机对 15 张同设置 Cycles 成片的 270 组误差，并核对当轮九次热帧的达标数。交叉检验不改变计时结果。" if n == 105 else "")}
{("另运行 `python3 trace_confirm_six.py` 复核第 112 轮选档、两批回执、18 帧及 6×18 组交叉误差。包中第 70、90、102、104 轮的 Cycles 回执仅用于核验场景和画质设置，历史时间不计价。标量复算不包含原始整幅浮点图。" if n == 113 else "")}
{("该组只用已核对过的历史 Cycles 图和时间。速度字段留空。历史耗时比不作为同批成绩。" if "cycles_baseline" in manifest else "")}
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
            122: [
                "cross.csv",
                "crops.npz",
                "flux.csv",
                "commands.csv",
                "price.csv",
                "regions.csv",
            ],
            128: [
                "cross.csv",
                "crops.npz",
                "flux.csv",
                "commands.csv",
                "price.csv",
                "regions.csv",
            ],
            132: [
                "cross.csv",
                "crops.npz",
                "flux.csv",
                "commands.csv",
                "price.csv",
                "regions.csv",
            ],
            140: [
                "cross.csv",
                "crops.npz",
                "flux.csv",
                "commands.csv",
                "price.csv",
                "regions.csv",
            ],
        }.get(n, []):
            z.write(d / f, d.name + "/" + f)
        if n == 113:
            z.write(
                Path(__file__).with_name("trace_confirm_six.py"), "trace_confirm_six.py"
            )
            with ZipFile(root / "round112" / "replay.zip") as previous:
                for name in previous.namelist():
                    if name.startswith("round112/") and ".." not in Path(name).parts:
                        z.writestr(name, previous.read(name))
            for f in ("selection.json", "six.csv", "historic.csv", "common_plate.csv"):
                z.write(d / f, d.name + "/" + f)
            for number in (70, 90, 102, 104, 112, 113):
                for f in ("plan.json", "actual.json"):
                    relative = Path(f"round{number}/cycles") / f
                    z.write(root / relative, str(relative))
    print(
        "Cross max NRMSE",
        entries[0]["cross_linear_worst_pct"],
        "energy",
        entries[0]["cross_energy_worst_pct"],
    )


if __name__ == "__main__":
    for n in sys.argv[2:]:
        package(Path(sys.argv[1]), int(n))

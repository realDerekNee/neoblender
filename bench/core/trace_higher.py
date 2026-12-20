"""Three independent native 128-spp films vs independent Cycles CPU controls."""

import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, MINT, canvas
from trace_closeup import stat
from trace_room_grid import LOCAL, SEEDS, WIDTH, build, img, load, pm, view


def score(root, n=157, render=True):
    d = root / f"round{n}"
    q = []
    zones = []
    results = []
    for name, w in WIDTH.items():
        checks = []
        for k in ["raw", "linear"]:
            images = []
            refs = []
            for seed in SEEDS:
                tag = f"r{n}_early_{seed}"
                p = LOCAL / name / f"{tag}.{k}"
                r = load(d / name / tag / "actual.json")
                assert pm.digest(p) == r[k]
                if k == "linear":
                    results.append(
                        {
                            "scene": name,
                            "seed": seed,
                            "trace": r["trace_ms"][1],
                            "den": r["denoise_ms"][1],
                            "ms": r["ms"][1],
                        }
                    )
                images.append(img(p, w))
                refs.append(img(root / f"round149/cpu/{name}_128_{seed}.f32", w))
            for target, ref in zip(SEEDS, refs, strict=True):
                for seed, a in zip(SEEDS, images, strict=True):
                    bias, error = stat(a, ref)
                    rec = {
                        "scene": name,
                        "stage": k,
                        "seed": seed,
                        "target": target,
                        "bias": bias,
                        "error": error,
                        "ok": abs(bias) <= 2 and error <= 6,
                    }
                    q.append(rec)
                    if k == "linear":
                        checks.append(rec)
            mean = np.mean(images, axis=0)
            truth = np.mean(refs, axis=0)
            # E[(X-Y)^2] across all independent pairs exactly equals
            # the squared difference of sample means plus both variances.
            delta = (mean - truth) ** 2
            neo_var = np.var(images, axis=0)
            cy_var = np.var(refs, axis=0)
            total = delta + neo_var + cy_var
            y, x = np.indices(mean.shape[:2])
            z = {
                "full": x >= 0,
                "high": truth.mean(-1) > 1,
                "other": truth.mean(-1) <= 1,
            }
            if name == "classroom":
                z["right"] = (x >= w * 3 // 4) & (y < 180)
            for label, mask in z.items():
                if not mask.any():
                    continue
                power = total[mask].sum()
                bias, error = stat(mean[mask], truth[mask])
                zones.append(
                    {
                        "scene": name,
                        "stage": k,
                        "region": label,
                        "pixels": mask.sum(),
                        "bias": bias,
                        "mean_error": error,
                        "share": power / total.sum(),
                        "mean_delta": delta[mask].sum() / power,
                        "neo_var": neo_var[mask].sum() / power,
                        "cycles_var": cy_var[mask].sum() / power,
                    }
                )
        print(
            name,
            sum(x["ok"] for x in checks),
            np.round(
                [max(abs(x["bias"]) for x in checks), max(x["error"] for x in checks)],
                4,
            ),
        )
        if render:
            pic, _, text = canvas(3 * w + 88, 1310)
            title = "教室" if name == "classroom" else "Monster"
            text(
                24,
                36,
                title + "   /   相同相机、原始输出尺寸，128 spp 交叉",
                24,
                FG,
                True,
            )
            for col, label in enumerate(
                ["Cycles CPU 128", "Neo Metal 32", "Neo Metal 128"]
            ):
                text(22 + col * (w + 22), 84, label, 20, MINT, True)
            exe = build(False, (w, 360))
            for idx, s in enumerate(SEEDS):
                paths = [
                    root / f"round149/cpu/{name}_128_{s}.f32",
                    LOCAL / name / f"r149_early_{s}.linear",
                    LOCAL / name / f"r{n}_early_{s}.linear",
                ]
                for col, path in enumerate(paths):
                    pic.paste(
                        view(exe, path, w), (22 + col * (w + 22), 109 + idx * 396)
                    )
                text(22, 486 + idx * 396, f"种子 {s}    ·    AgX 统一曝光 0", 16, FG)
            pic.save(d / f"{name}.png")
    for key, rows in [("comparisons", q), ("variance", zones), ("timing", results)]:
        save(d / f"{key}.csv", rows)


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve(), int(sys.argv[2]), "quick" not in sys.argv)

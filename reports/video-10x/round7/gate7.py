"""Rescore native 1080p inputs, never compare an I frame to a P or B frame."""

import sys
from pathlib import Path
from statistics import mean

here7 = Path(__file__).resolve().parent
sys.path.insert(0, str(here7.parent / "round6"))
from assess6 import cases, read, values, costs, stock_time, save, table  # noqa:E402


def native(tag, scene, i):
    return read(tag, scene, i, True)[1]


def compare(scene, tag, images=native, timer=costs):
    rows = []
    regions = ["front", "window"] if scene == "classroom" else ["metal"]
    for i in cases[scene]:
        truth = read("truth", scene, i)[0]
        base = values(native("base64", scene, i), truth, scene)[0]
        result = values(images(tag, scene, i), truth, scene)[0]
        timing = timer(tag, scene, i)
        rows.append(
            dict(
                scene=scene,
                tag=tag,
                frame=i,
                **{"base_" + k: v for k, v in base.items()},
                **result,
                **timing,
            )
        )
    summary = {
        k: mean(v[k] for v in rows) for k in list(rows[0])[3:] if all(v[k] is not None for v in rows)
    }
    seconds = (
        summary["fixed"]
        + 240 * (summary["path"] + summary["resolve"] + summary["post"])
        + sum(v["failed"] for v in rows)
    )
    speed = float(stock_time[scene]["success"]) / seconds
    accept = (
        summary["psnr"] >= summary["base_psnr"] - 0.30
        and summary["ssim"] >= summary["base_ssim"] - 0.003
        and all(summary[k] <= summary["base_" + k] for k in regions)
    )
    record = dict(
        scene=scene,
        tag=tag,
        **summary,
        estimated=seconds,
        speed=speed,
        quality=accept,
        passed=bool(accept and speed >= 5),
    )
    print(
        scene,
        tag,
        *(f"{k} {summary['base_' + k]:.5f} -> {summary[k]:.5f}" for k in ("psnr", "ssim", *regions)),
        f"{speed:.5f}x",
        record["passed"],
    )
    return rows, record


if __name__ == "__main__":
    poses = []
    groups = []
    for s in cases:
        rows, rec = compare(s, "offset21")
        poses.extend(rows)
        groups.append(rec)
    if "--verify" in sys.argv:
        for name, rs in [("preflight.csv", poses), ("gate.csv", groups)]:
            assert table(here7 / name) == [
                {k: str(r.get(k, "")) for k in table(here7 / name)[0]} for r in rs
            ]
    else:
        save(here7 / "preflight.csv", poses)
        save(here7 / "gate.csv", groups)

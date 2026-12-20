"""Camera-branch partition for two fixed linear windows. Excludes denoising and timing."""

from session8 import align, base, slot
from pathlib import Path
import numpy as np
import os, sys, json
from evidence import table

zones = [("perfume", 696, 384), ("crescent", 792, 732)]
offsets = [1237 + j * 3343 for j in range(32)]
blender_seeds = [347 + j * 7321 for j in range(8)]
home = base / "passes"
home.mkdir(exist_ok=True)


def cy(count):
    job = [
        [n, x, y, 2048, seed, str(home / f"{n}-{seed}.npz")]
        for seed in blender_seeds[:count]
        for n, x, y in zones
    ]
    while todo := [r for r in job if not Path(r[-1]).exists()]:
        p = home / "cycles.json"
        p.write_text(json.dumps(todo[:8]))
        data, _ = slot.dispatch(
            [
                slot.lease.blender,
                "-b",
                "--factory-startup",
                "-t",
                4,
                "--python-exit-code",
                1,
                "-P",
                slot.v / "linear_blender.py",
                "--",
                p,
            ],
            home / "cycles.log",
        )
        assert "FILM " in data and np.load(todo[0][-1])["data"].shape == (32, 32, 37)
        print(data.split("FILM ")[-1][:100], flush=True)


def cpu(tag, count, legacy=False):
    folder = home / (tag + ("-legacy" if legacy else ""))
    folder.mkdir(exist_ok=True)
    align("perfume")
    if legacy:
        os.environ["NB_LEGACY_TRANSPORT"] = "1"
    job = [
        (base.parent / "vol5/edition" / n / "035.nb", folder / f"{n}-{seed}", 512, seed, x, y, 12, 12)
        for seed in offsets[:count]
        for n, x, y in zones
    ]
    exe = next((base / tag).glob("neoblender_render-*"))
    while todo := [r for r in job if not r[1].with_suffix(".glass.aov").exists()]:
        p = folder / "manifest.txt"
        p.write_text("".join(" ".join(map(str, j)) + "\n" for j in todo[:24]))
        prefix = str(folder / "scratch")
        data, cost = slot.dispatch(
            [exe, "volume_branch_window", "--ignored", "--nocapture", "--test-threads=1"],
            folder / "cpu.log",
            test=True,
            BENCH_REQUIRE_GPU="0",
            BENCH_DEVICE="cpu",
            NB_DUMP_AOV=prefix,
            NB_GLASS_SPLIT=prefix,
            NB_BRANCH_WINDOWS=str(p),
            DENOISE="0",
        )
        assert data.count("BRANCH ") == min(24, len(todo))
        print(len(todo), round(cost, 3), flush=True)


def cycles_pass(f):
    m = np.load(f)
    pos = (m["data"].shape[0] - 12) // 2
    fields = {
        str(k).split(".")[1]: m["data"][pos : pos + 12, pos : pos + 12, j : j + 3].astype(float)
        for j, k in enumerate(m["names"])
        if k.endswith(".R")
    }
    out = {}
    for k in ["Glossy", "Transmission", "Diffuse", "Volume"]:
        out[k] = (fields[k + " Direct"] + fields[k + " Indirect"]) * fields.get(k + " Color", 1)
    diff = fields["Combined"] - sum(out.values())
    assert np.max(np.abs(diff)) < 1e-3, np.abs(diff).max()
    return np.stack([out["Volume"] + out["Diffuse"], out["Glossy"], out["Transmission"]]).mean((1, 2))


def native(f):
    a = np.fromfile(f, "<f4", offset=20).reshape(12, 12, 3, 11)
    return a[:, :, :, :3].astype(float).mean((0, 1))


def compare(tags):
    rows = []
    for n, x, y in zones:
        for tag in ["cycles", *tags]:
            files = (
                sorted(home.glob(f"{n}-*.npz"))
                if tag == "cycles"
                else sorted((home / tag).glob(f"{n}-*.glass.aov"))
            )
            if not files:
                continue
            p = np.stack([(cycles_pass if tag == "cycles" else native)(f) for f in files])
            p = np.concatenate([p, p.sum(axis=1, keepdims=True)], axis=1)
            print(
                n,
                tag,
                len(p),
                p.mean(0)[:, 0].round(6),
                "SE",
                (p.std(0, ddof=1) / len(p) ** 0.5)[:, 0].round(6),
            )
            for j, k in enumerate(("other", "glossy", "transmission", "total")):
                for c, channel in enumerate("rgb"):
                    a = p[:, j, c]
                    rows.append(
                        dict(
                            scene=n,
                            x=x,
                            y=y,
                            engine=tag,
                            n=len(a),
                            spp=(1024 if home.name == "cpu-passes" else 2048) if tag == "cycles" else 512,
                            path=k,
                            channel=channel,
                            mean=a.mean(),
                            se=a.std(ddof=1) / len(a) ** 0.5,
                            independent=" ".join(map(str, a)),
                        )
                    )
    if rows:
        table(home / "parts.csv", rows)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "cycles":
        cy(int(args[0]))
    if mode == "cpu":
        cpu(args[0], int(args[1]), "legacy" in args)
    if mode == "compare":
        compare(args)

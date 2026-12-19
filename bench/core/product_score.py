"""Offline evaluation of the three 720p Studio scenes, against engine-specific raw references."""

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from score import csvout, pixels

root = Path(sys.argv[1]).resolve()
studio = root.parent / "round1"
dest = root / "round13"
controls = root / os.environ.get("NB_BENCH_CONTROLS", "round13")
assert controls.parent == root and controls.name.startswith("round") and controls.name[5:].isdecimal()
subjects = ("phone_dark", "perfume_glass", "speaker_light")


def db(v):
    return round(-10 * math.log10(max(v, 1e-16)), 5)


class Ref:
    def __init__(self, f):
        self.x = pixels(f)
        assert self.x.shape == (720, 1280, 3)
        self.mx = self.mu(self.x)
        self.xx = (self.mu(self.x**2) - self.mx**2) * (49 / 48)
        e = ((self.x - uniform_filter(self.x, (3, 3, 1))) ** 2).mean(axis=-1)
        self.edges = e >= np.quantile(e, 0.9)

    @staticmethod
    def mu(x):
        return uniform_filter(x, (7, 7, 1))

    def maps(self, path):
        y = pixels(path)
        assert y.shape == self.x.shape
        v = y - self.x
        e = np.square(v).mean(axis=-1)
        my = self.mu(y)
        yy = (self.mu(y**2) - my**2) * (49 / 48)
        xy = (self.mu(self.x * y) - self.mx * my) * (49 / 48)
        a = (2 * self.mx * my + 0.01**2) / (self.mx**2 + my**2 + 0.01**2)
        b = (2 * xy + 0.03**2) / (self.xx + yy + 0.03**2)
        return v, e, (a * b).mean(-1)

    def measure(self, path):
        v, e, ssim = self.maps(path)
        return {
            "psnr": db(e.mean()),
            "ssim": round(float(ssim[3:-3, 3:-3].mean()), 7),
            "edge_db": db(e[self.edges].mean()),
            "outliers": int((np.abs(v).max(-1) * 255 > 24.00001).sum()),
        }


def rows_of(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def point(scene, engine, name, x, ref):
    assert (x["w"], x["h"], x["device"].lower()) == (1280, 720, "metal")
    return dict(
        scene=scene,
        engine=engine,
        setting=name,
        spp=x["spp"],
        ms=round(x["warm_ms"], 3),
        trace_ms=round(x.get("trace_ms", 0), 3) or "",
        denoise_ms=round(x.get("denoise_ms", 0), 3) or "",
        denoiser=x["denoiser"],
        **ref.measure(x["png"]),
    )


def baseline():
    # No GPU. Only read the primary measurement records. Do not use interpolated times.
    for engine, run, key, filter_key in [
        ("classic", "eq5c", "nbref", "nb_"),
        ("core", "eq5", "nbref", "nb_"),
        ("cycles", "eq5", "ref", "cyc_"),
    ]:
        part = dest / (engine + ".csv")
        if part.is_file():
            continue
        data = json.loads((studio / run / "results.json").read_text())
        rows = []
        for scene in subjects:
            r = data[scene]
            f = r[key]
            assert f["spp"] == 8192 and f["device"].lower() == "metal" and not f.get("denoise")
            ref = Ref(f["png"])
            count = 0
            for k, v in r.items():
                if k.startswith(filter_key) and isinstance(v, list):
                    for x in v:
                        rows.append(point(scene, engine, k, x, ref))
                        count += 1
            print(scene, engine, count, flush=True)
            assert count == (19 if engine == "cycles" else 51)
        csvout(part, rows)


def require_historical(stage):
    """No new speed tables from the old, unmatched Studio settings."""
    if stage not in {f"round{i}" for i in range(13, 37) if i != 33}:
        raise ValueError("Legacy ratios are frozen. Use physics_r2.sh and matched, timed Cycles settings.")


def gate(row, target):
    """A necessary display check only. R2 raw acceptance and timing are separate."""
    try:
        for name in ("psnr", "ssim", "edge_db"):
            x, y = float(row[name]), float(target[name])
            if not (math.isfinite(x) and math.isfinite(y) and x >= y):
                return False
        a, b = float(row["outliers"]), float(target["outliers"])
        return a.is_integer() and b.is_integer() and 0 <= a <= b <= 720 * 1280
    except (KeyError, ValueError, OverflowError, TypeError):
        return False


def legacy_gate(row, target):
    """Replay the frozen R1 3-metric decisions for historical reports only."""
    return all(float(row[k]) >= float(target[k]) for k in ("psnr", "ssim", "edge_db"))


def cheapest(rows):
    return min(rows, key=lambda x: float(x["ms"]), default=None)


def best_baselines(scene, *, confirm=True):
    raw = {
        e: [i for i in rows_of(dest / (e + ".csv")) if i["scene"] == scene]
        for e in ("classic", "core", "cycles")
    }
    target = next(i for i in raw["classic"] if i["setting"] == "nb_auto" and i["spp"] == "128")
    old = {e: cheapest([r for r in rr if legacy_gate(r, target)]) for e, rr in raw.items()}
    if confirm:
        fresh = {r["engine"]: r for r in rows_of(controls / "controls.csv") if r["scene"] == scene}
        assert set(fresh) == {"classic", "cycles"}
        for k, r in fresh.items():
            assert r.pop("passed") == "True" and legacy_gate(r, target), r
            assert (r["setting"], r["spp"]) == (old[k]["setting"], old[k]["spp"])
            old[k] = r
    return target, old


def base_path(row):
    if row["engine"] in ("classic", "cycles"):
        s = row["scene"]
        f = (
            controls / (s + "_control.jsonl")
            if row["engine"] == "classic"
            else controls / "cycles_check" / (s + ".json")
        )
        rec = json.loads(f.read_text())
        assert rec["spp"] == int(row["spp"])
        return rec["png"]
    data = json.loads((studio / "eq5" / "results.json").read_text())
    entries = data[row["scene"]][row["setting"]]
    return next(x["png"] for x in entries if int(x["spp"]) == int(row["spp"]))


def compare(stage, labels, title):
    from score import sheet

    require_historical(stage)
    d = root / stage
    scores = []
    wins = []
    pictures = []
    for scene in subjects:
        target, old = best_baselines(scene)
        strict = int(stage.removeprefix("round")) >= 33
        if strict:
            target = old["cycles"]
        data = json.loads((studio / "eq5" / "results.json").read_text())[scene]
        ref = Ref(data["nbref"]["png"])
        mine = []
        paths = {}
        for label in labels[scene]:
            src = d / f"{scene}_{label}.jsonl"
            for x in (json.loads(line) for line in src.read_text().splitlines()):
                assert x["denoise"] and x["scene"] == scene
                row = point(scene, "prototype", label, x, ref)
                mine.append(row)
                paths[label, x["spp"]] = x["png"]
        best = cheapest([x for x in mine if legacy_gate(x, target)])
        if not best:
            best = max(mine, key=lambda x: x["psnr"])
        scores.extend(dict(x, passed=legacy_gate(x, target)) for x in mine)
        for label, x in [("target", target), *old.items(), ("prototype", best)]:
            ok = legacy_gate(x, target)
            ratios = {
                f"vs_{key}": round(float(old[key]["ms"]) / float(x["ms"]), 4)
                if ok and (not strict or legacy_gate(x, old[key])) else ""
                for key in ("classic", "cycles")
            }
            wins.append(dict(x, engine=label, passed=ok, **ratios))
        tiles = []
        for label, row in [("Cycles", old["cycles"]), ("原路径", old["classic"]), ("新内核", best)]:
            path = paths[row["setting"], row["spp"]] if row is best else base_path(row)
            desc = f"{label}  {int(row['spp'])} spp   ·   {float(row['ms']):.0f} ms   ·   {float(row['psnr']):.2f} dB"
            if not legacy_gate(row, target):
                desc += "  未达标"
            tiles.append((path, desc))
        tiles.append((data["nbref"]["png"], "NeoBlender   ·   8192 spp   ·   参考"))
        strip = []
        for n, (path, subtitle) in enumerate(tiles):
            sub = d / f"{scene}_crop_{n}.png"
            with Image.open(path) as im:
                im.crop((384, 32, 896, 708)).save(sub)
            strip.append((sub, subtitle))
        pictures.append(strip)
        print(scene, best)
    csvout(d / "measurements.csv", scores)
    csvout(d / "speed.csv", wins)
    view = "720p   /   1:1   /   PSNR 对各自 8192 spp"
    if strict:
        view += "   /   门槛取计时 Cycles 档"
    sheet(d / "compare.png", title, pictures, view=view)


def cost():
    import re
    from statistics import median

    from score import records

    def logs(scene, kind):
        raw = (dest / f"{scene}_{kind}.log").read_text()
        return raw.split("clear / flock")[-1]

    def isolated(scene, kind):
        p = logs(scene, kind)
        rows = re.findall(
            r"resolve=([.0-9]+)ms traversal=([.0-9]+)ms .* shading=([.0-9]+)ms shadow traversal=([.0-9]+)ms",
            p,
        )
        assert len(rows) == 3, (scene, kind, rows)
        return [median(map(float, v)) for v in zip(*rows[1:])]

    def pix(scene, kind):
        return pixels(records(dest / f"{scene}_{kind}.jsonl")[0]["png"])

    stages = []
    timers = []
    for scene in subjects:
        queue, traverse, shade, shadow = isolated(scene, "profile")
        no_direct = isolated(scene, "ablate")[2]
        direct = shade - no_direct
        wf = logs(scene, "wf")
        delta = np.abs(pix(scene, "wf") - pix(scene, "profile"))
        normal = pix(scene, "ordinary")
        default_delta = np.abs(normal - pix(scene, "wf"))
        for e in ("classic", "core"):
            x = next(
                r
                for r in rows_of(dest / f"{e}.csv")
                if r["scene"] == scene and r["setting"] == "nb_auto" and r["spp"] == "128"
            )
            stages.append(
                dict(
                    scene=scene,
                    engine=e,
                    ms=x["ms"],
                    trace_ms=x["trace_ms"],
                    denoise_ms=x["denoise_ms"],
                    other_ms=round(float(x["ms"]) - float(x["trace_ms"]) - float(x["denoise_ms"]), 3),
                    trace_pct=round(100 * float(x["trace_ms"]) / float(x["ms"]), 2),
                    **{
                        k: round(v, 3) if e == "core" else ""
                        for k, v in {
                            "queue_camera_resolve": queue,
                            "traversal": traverse,
                            "shadow": shadow,
                            "shade": shade,
                            "direct_increment": direct,
                            "shade_without_direct": no_direct,
                            "raw_wf_gpu": median(map(float, re.findall(r"gpu kernel +([.0-9]+)", wf)[1:])),
                            "raw_main_gpu": median(
                                map(float, re.findall(r"gpu kernel +([.0-9]+)", logs(scene, "ordinary"))[1:])
                            ),
                            "peak_profile_delta": delta.max() * 255,
                            "main_to_wf_db": db(np.mean(default_delta**2)),
                        }.items()
                    },
                )
            )
        if scene == "perfume_glass":
            continue
        for b in ("0", "auto", "small"):
            t = re.findall(
                r"commands n=(\d+) p50=([.0-9]+) p99=([.0-9]+) max=([.0-9]+) span=([.0-9]+)",
                logs(scene, "band" + b),
            )
            assert len(t) == 3, t
            t = np.array(t, dtype=np.float64)[1:]
            a = np.fromfile(dest / f"{scene}_band{b}.aov", dtype="<f4", offset=8)
            assert a.size == 1280 * 720 * 9 and np.isfinite(a).all()
            if b == "0":
                base = a
            timers.append(
                {
                    "scene": scene,
                    "mode": b,
                    "buffers": int(t[0, 0]),
                    "median_ms": round(np.median(t[:, 1]), 4),
                    "p99_ms": round(t[:, 2].max(), 4),
                    "max_ms": round(t[:, 3].max(), 4),
                    "span": round(t[:, 4].max(), 4),
                    "kernel_ms": round(
                        median(map(float, re.findall(r"gpu kernel +([.0-9]+)", logs(scene, "band" + b))[1:])),
                        3,
                    ),
                    "unequal_f32": int((base.view("u4") != a.view("u4")).sum()),
                    "float_count": a.size,
                }
            )
    csvout(dest / "cost.csv", stages)
    csvout(dest / "bands.csv", timers)


def profile():
    cost()
    compare(
        "round13",
        {s: ["cap", "match", "adjacent"] for s in subjects},
        "缩短 Metal 命令   /   以原路径 128 spp 为门槛",
    )


def pilot():
    compare(
        "round14",
        {
            s: [f"p{16 if s == 'speaker_light' else 8}_{den}" for den in ("metal-nn", "quality")]
            for s in subjects
        },
        "按首轮材质与法线分配样本   /   同画质门槛",
    )


if __name__ == "__main__":
    {"baseline": baseline, "profile": profile, "cost": cost, "pilot": pilot}[sys.argv[2]]()

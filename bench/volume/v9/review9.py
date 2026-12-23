"""Score recorded full images only, never replay previews. Sum complete 13-frame groups."""

import re, csv, json, sys
from pathlib import Path
import numpy as np
from run9 import base, base8, order
from gate9 import check, summary, sites
from evidence import load


def dump(p, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with p.open("w") as w:
        c = csv.DictWriter(w, fields, lineterminator="\n")
        c.writeheader()
        c.writerows(rows)


def native(d, n):
    rows = []
    tag = d.parent.parent.name
    assert n == d.name and d.parent.name in ("study", "take")
    assert (d.parent.parent / "source").is_file()
    stamp = (d.parent.parent / "source").read_text().strip()
    records = load(d / "cost.jsonl")
    for v in records:
        i = int(v["name"]) + 1
        rendered = d / (v["name"] + ".png")
        spp = v["spp"]
        m = v.get("minimum", 0)
        first = v["first"]
        assert len({(r["spp"], r.get("minimum", 0)) for r in records}) == 1
        assert v["trace"] > 0 and v["denoise"] > 0
        top = v.get("top", v.get("refined", 0))
        row = dict(
            engine="NeoBlender",
            tag=tag,
            build=stamp,
            seconds=v["total"] / 1000,
            through_png=v["png"] / 1000,
            first=first,
            setup=v["prep"] / 1000,
            trace=v["trace"] / 1000,
            oidn=v["denoise"] / 1000,
            other=(v["total"] - v["prep"] - v["trace"] - v["denoise"]) / 1000,
            minimum=m or spp,
            middle=v.get("middle", ""),
            max_spp=spp,
            effective=v.get("effective", spp),
            receiver=v.get("receiver", ""),
            receiver_pixels=v.get("refined", 0) - v.get("edge_pixels", v.get("refined", 0)),
            mid_pixels=v.get("edge_pixels", v.get("refined", 0)) - top,
            top_pixels=top,
        )
        row.update(check(n, i, rendered))
        rows.append(row)
    return rows


def stock(d, n, cap, threshold=100):
    rows = []
    for r in load(d / "ladder/raw.jsonl"):
        if (r["scene"], r["max_spp"], round(r["threshold"] * 10000)) != (n, cap, threshold):
            continue
        assert (
            r["seed"] == 4727 and r["minimum"] == 8 and r["adaptive"] and r["passes"] == "RGB_ALBEDO_NORMAL"
        )
        assert r["quality"] == "HIGH" and r["prefilter"] == "ACCURATE" and r["denoiser"] == "OPENIMAGEDENOISE"
        assert (r["indirect"], r["blur"], r["glossy"]) == (10, 1, 4)
        row = dict(
            engine="Cycles OIDN",
            tag=d.name + "-" + str(cap) + "-" + str(threshold),
            seconds=r["render_s"],
            through_png=r["png_s"],
            first=r["first"],
            setup=r["setup_s"],
            minimum=r["minimum"],
            max_spp=cap,
            threshold=r["threshold"],
        )
        row.update(check(n, r["frame"], Path(r["path"])))
        rows.append(row)
    return rows


def mixed(folder):
    rows = []
    for r in load(folder / "raw.jsonl"):
        assert not r["probe"] and not r.get("replay") and r["seed"] == 4727
        seeds = {j["seed"] for j in load(Path(r["src"]).parent / "timings.jsonl")}
        assert not {r["seed"], r["seed"] + 827} & seeds
        assert r["settings"] == {
            k: json.loads((base8 / "saved.json").read_text())["perfume"]["cycles"][k] for k in r["settings"]
        }
        assert abs(r["render"] + r["exr"] + r["mix"] + r["agx"] - r["elapsed"]) < 1e-6
        row = dict(
            engine="Cycles + regions" if r.get("focus") else "Cycles + raw",
            tag=folder.name,
            seconds=r["elapsed"],
            through_png=r["elapsed"] + r["png"],
            first=r["first"],
            setup=r["setup"],
            render=r["render"],
            exr=r["exr"],
            composite_and_regions=r["mix"],
            agx=r["agx"],
            regions=json.dumps(r.get("regions", [])),
            minimum=8,
            max_spp=r["cap"],
            threshold=r["threshold"],
            regional_spp=r.get("focus", 0),
        )
        row.update(check("perfume", r["frame"], Path(r["out"]) / "mix.png"))
        rows.append(row)
    return rows


def rollup(rows):
    z = summary(rows)
    row = rows[0]
    result = dict(
        scene=row["scene"],
        engine=row["engine"],
        tag=row["tag"],
        minimum=row["minimum"],
        max_spp=row["max_spp"],
        region_spp=row.get("regional_spp", ""),
        **z
    )
    for k in (
        "seconds",
        "through_png",
        "setup",
        "trace",
        "oidn",
        "other",
        "render",
        "exr",
        "composite_and_regions",
        "agx",
    ):
        if k in row:
            result[k] = sum(e[k] for e in rows)
    result["starts"] = sum(e["first"] for e in rows)
    result["mean_spp"] = np.mean([e["effective"] for e in rows]) if "effective" in row else ""
    result["mean_top_percent"] = (
        100 * np.mean([e["top_pixels"] for e in rows]) / 2073600 if "top_pixels" in row else ""
    )
    result["min_ssim"] = min(e["margin_ssim"] for e in rows)
    result["min_psnr"] = min(e["margin_psnr"] for e in rows)
    for k in ["failed", "failed_local"]:
        if k in result:
            result[k] = " ".join(map(str, result[k]))
    return result


def diag(out):
    rows = []
    for d in sorted(base.glob("isolated*/study/*")):
        if not (d / "cost.jsonl").exists():
            continue
        r = load(d / "cost.jsonl")[-1]
        match = re.findall(
            "isolated passes .*?queue/raygen/resolve=([.0-9]+)ms traversal=([.0-9]+)ms .*?shading=([.0-9]+)ms shadow traversal=([.0-9]+)ms",
            (d / "log.txt").read_text(),
        )
        assert match
        q, t, s, h = map(float, match[-1])
        rows.append(
            dict(
                profile=d.parent.parent.name,
                scene=d.name,
                frame=int(r["name"]) + 1,
                queue_raygen_resolve_ms=q,
                traversal_ms=t,
                shading_ms=s,
                shadow_traversal_ms=h,
                shading_pct=100 * s / (q + t + s + h),
            )
        )
    dump(out / "profile.csv", rows)


def gather(out, release=None):
    stamp = (base / release / "source").read_text().strip() if release else None
    out.mkdir(parents=True, exist_ok=True)
    diag(out)
    configs = []
    for n, v, b, cap in [
        ("perfume", "pilot", "take", 96),
        ("phone", "pilot-4096-96", "study", 1024),
        ("stage", "pilot-48-0", "study", 64),
    ]:
        configs.append(native(base8 / v / b / n, n))
        configs.append(stock(base8, n, cap))
    if (base / "ladder/raw.jsonl").exists():
        for n, cap, t in sorted(
            {
                (j["scene"], j["max_spp"], round(j["threshold"] * 10000))
                for j in load(base / "ladder/raw.jsonl")
            }
        ):
            configs.append(stock(base, n, cap, t))
    for d in sorted(base.glob("*/study/*/cost.jsonl")):
        if not d.parents[3] == base or d.parents[2].name.startswith("isolated"):
            continue
        configs.append(native(d.parent, d.parent.name))
    for d in sorted(base.glob("*/raw.jsonl")):
        if not d.parent.name.startswith(("roi", "cy-", "soft")):
            continue
        configs.append(mixed(d.parent))
    rows = [x for g in configs for x in g]
    scores = [rollup(g) for g in configs]
    for s in scores:
        print(
            s["scene"],
            s["tag"],
            s["tested"],
            s["numeric"],
            s.get("hits", ""),
            s.get("f1", ""),
            s["failed"],
            round(s["seconds"], 2),
            s["passed"],
            flush=True,
        )
    pairs = []
    for n in ("perfume", "phone", "stage"):
        groups = []
        for native_flag in (False, True):
            candidates = [
                (s["seconds"], k)
                for k, s in enumerate(scores)
                if s["scene"] == n
                and s["passed"]
                and (s["engine"] == "NeoBlender") == native_flag
                and (
                    s["tag"].startswith("vol9-")
                    or s["engine"].startswith("Cycles +")
                    or (
                        native_flag
                        and s["tag"] not in {"pilot", "pilot-4096-96", "pilot-48-0"}
                        and (not stamp or configs[k][0]["build"] == stamp)
                    )
                )
            ]
            if not candidates:
                break
            groups.append(configs[min(candidates)[1]])
        if len(groups) < 2:
            continue
        cy, nb = groups

        def total(g, starts=True):
            return sum(e["seconds"] for e in g if starts or e["frame"] in warm)

        warm = set.intersection(*[{e["frame"] for e in g if not e["first"]} for g in groups])
        ratios = [
            next(e["seconds"] for e in cy if e["frame"] == j)
            / next(e["seconds"] for e in nb if e["frame"] == j)
            for j in order
        ]
        pairs.append(
            dict(
                scene=n,
                cycles=cy[0]["tag"],
                neo=nb[0]["tag"],
                cycles_s=total(cy),
                neo_s=total(nb),
                ratio=total(cy) / total(nb),
                minimum_frame=min(ratios),
                median_frame=np.median(ratios),
                maximum_frame=max(ratios),
                warm_frames=len(warm),
                warm_ratio=total(cy, False) / total(nb, False) if warm else "",
                with_png=sum(e["through_png"] for e in cy) / sum(e["through_png"] for e in nb),
                both_with_setup=(total(cy) + sum(e["setup"] for e in cy)) / total(nb),
                both_without_setup=total(cy) / (total(nb) - sum(e["setup"] for e in nb)),
            )
        )
    dump(out / "frames.csv", rows)
    dump(out / "tiers.csv", scores)
    dump(out / "ratios.csv", pairs)
    print(pairs)


if __name__ == "__main__":
    gather(Path(sys.argv[1]), *sys.argv[2:])

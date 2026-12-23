#!/usr/bin/env python3
"""NeoBlender (NVIDIA OptiX backend) vs Blender Cycles (OptiX + GPU denoiser) on the same GPU, at equal quality.

For every scene the same NeoBlender scene is rendered by both: NeoBlender through the `gpu_bench` example
(in-process, warm), Cycles inside one persistent Blender process (bench/cycles_gpu_bench.py, persistent data on) on
the `.blend` NeoBlender exports. Quality = PSNR / SSIM of the 8-bit AgX images against a high-sample Cycles
reference (no denoiser, no adaptive sampling). Speed at equal quality: for each NeoBlender point, the time Cycles
needs for the same PSNR (log-time interpolation along its sample sweep, best of its two GPU denoisers).

Round 2 adds adaptive sampling on both sides (stages nb_adapt / cyc_adapt: NeoBlender NB_ADAPTIVE thresholds,
Cycles noise thresholds, larger maximum sample counts) and a tier table: the quality NeoBlender reaches at 4 / 16 /
128 fixed samples (own reference), and the fastest configuration of each renderer that reaches it.

Run on the GPU machine (needs numpy, pillow, scikit-image; NEOBLENDER_BLENDER pointing at the Blender binary):
  cargo build --release -p neoblender-cli --features cuda --bin neoblender
  cargo build --release -p neoblender-render --features cuda --example gpu_bench
  python3 bench/nvidia_vs_cycles.py --out DIR [--stages export,ref,nb,cycles,anim,report] [--w 1280 --h 720]
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent.parent
HB = ROOT / "target" / "release" / "neoblender"
GB = ROOT / "target" / "release" / "examples" / "gpu_bench"
CYC = ROOT / "bench" / "cycles_gpu_bench.py"
BLENDER = os.environ.get("NEOBLENDER_BLENDER", "blender")

STILLS = {
    "q01_glass_transmission": ROOT / "bench/scenes/q01_glass_transmission.nb",
    "q02_caustics": ROOT / "bench/scenes/q02_caustics.nb",
    "02_studio_product_turntable": ROOT / "examples/02_studio_product_turntable.nb",
    "03_robot_arm_ik": ROOT / "examples/03_robot_arm_ik.nb",
    "01_precision_flange": ROOT / "examples/01_precision_flange.nb",
    "04_architectural_pavilion": ROOT / "examples/04_architectural_pavilion.nb",
}
ANIMS = ["02_studio_product_turntable", "03_robot_arm_ik"]


def sh(cmd, env=None):
    cmd = [str(c) for c in cmd]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(" ".join(cmd) + "\n" + r.stdout[-3000:] + r.stderr[-3000:])
    return r.stdout + r.stderr


def jsonl(txt, prefix=""):
    out = []
    for line in txt.splitlines():
        if prefix and not line.startswith(prefix):
            continue
        line = line[len(prefix):].strip()
        if line.startswith("{"):
            out.append(json.loads(line))
    return out


def cycles(blend, args):
    # A script error exits non-zero (Blender's default is 0), and no result row is an error too: both raise with
    # Blender's last lines, so a caller's retry runs it again.
    txt = sh([BLENDER, "-b", "--python-exit-code", "1", blend, "--python", CYC, "--", json.dumps(args)])
    rows = jsonl(txt, "CYCLESJSON ")
    if not rows:
        raise RuntimeError("no CYCLESJSON from Blender: " + "\n".join(txt.splitlines()[-8:]))
    return rows


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def metrics(img, ref):
    a, b = load(img), load(ref)
    return {
        "psnr": round(float(peak_signal_noise_ratio(b, a, data_range=1.0)), 3),
        "ssim": round(float(structural_similarity(b, a, channel_axis=2, data_range=1.0)), 5),
    }


def font(size):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc"]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def tile(path, title, sub, w):
    im = Image.open(path).convert("RGB")
    h = int(im.height * w / im.width)
    im = im.resize((w, h), Image.LANCZOS)
    t = Image.new("RGB", (w, h + 58), (12, 12, 14))
    t.paste(im, (0, 58))
    d = ImageDraw.Draw(t)
    d.text((10, 6), title, fill=(240, 240, 240), font=font(20))
    d.text((10, 32), sub, fill=(170, 200, 255), font=font(16))
    return t


def err_tile(img, ref, title, w):
    a, b = load(img), load(ref)
    e = np.abs(a - b).mean(axis=2)
    e = np.clip(e * 8.0, 0, 1)  # x8 gain: 1/8 abs error = white
    heat = (np.stack([e, e * 0.75, e * 0.25], axis=2) * 255).astype(np.uint8)  # black = no error
    p = Path(img).with_suffix(".err.png")
    Image.fromarray(heat).save(p)
    return tile(p, title, "|error| x8 vs reference", w)


def sheet(tiles, cols, out):
    w = tiles[0].width
    h = max(t.height for t in tiles)
    rows = math.ceil(len(tiles) / cols)
    s = Image.new("RGB", (cols * w + (cols - 1) * 6, rows * h + (rows - 1) * 6), (0, 0, 0))
    for i, t in enumerate(tiles):
        s.paste(t, ((i % cols) * (w + 6), (i // cols) * (h + 6)))
    s.save(out)


def cycles_time_for(psnr, curve):
    """Minimal Cycles time reaching `psnr` on its (time, psnr) curve; (ms, exact) or (lower bound, False)."""
    pts = sorted(curve)
    best = None
    for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
        if p0 < psnr <= p1 and p1 > p0:
            f = (psnr - p0) / (p1 - p0)
            t = math.exp(math.log(t0) + f * (math.log(t1) - math.log(t0)))
            best = t if best is None else min(best, t)
    for t, p in pts:
        if p >= psnr:
            best = t if best is None else min(best, t)
    if best is None:
        return max(t for t, _ in pts), False
    if psnr < min(p for _, p in pts):
        # Below Cycles' lowest measured sample count: its time there is only an upper bound.
        return best, None
    return best, True


def mark_t(exact):
    # exact: interpolated; False: above Cycles' best measured quality (lower bound); None: below its lowest (upper bound)
    return "" if exact else ("> " if exact is False else "≤ ")


def mark_x(exact):
    return "" if exact else ("≥ " if exact is False else "≤ ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", default="export,ref,nb,cycles,anim,report")
    ap.add_argument("--scenes", default=",".join(STILLS))
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--ref-spp", type=int, default=8192)
    ap.add_argument("--nb-spp", default="1,2,4,8,16,32,64,128")
    ap.add_argument("--cyc-spp", default="4,8,16,32,64,128,256,512,1024")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--append", action="store_true", help="add the swept sample counts to existing Cycles / NB results")
    ap.add_argument("--anim-ref-spp", type=int, default=2048)
    ap.add_argument("--anim-nb-spp", default="4,8,16")
    ap.add_argument("--anim-cyc-spp", default="16,32,64,128")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--anim-temporal", default="1,0", help="NeoBlender animation runs with / without temporal filter")
    ap.add_argument("--nb-denoisers", default="oidn,optix", help="HB_DENOISER values for the NeoBlender sweeps")
    ap.add_argument("--nb-adapt", default="0.01,0.02,0.05", help="NB_ADAPTIVE noise thresholds (stage nb_adapt)")
    ap.add_argument("--nb-adapt-spp", default="96,128,192,256,512")
    ap.add_argument("--nb-adapt-denoisers", default="optix")
    ap.add_argument("--cyc-adapt", default="0.02,0.05", help="Cycles noise thresholds besides its default 0.01")
    ap.add_argument("--cyc-adapt-spp", default="128,256,512,1024")
    ap.add_argument("--tiers", default="4,16,128", help="NeoBlender fixed sample counts defining the quality tiers")
    a = ap.parse_args()
    out = Path(a.out)
    stages = set(a.stages.split(","))
    scenes = a.scenes.split(",")
    W, H = a.w, a.h
    nb_dens = a.nb_denoisers.split(",")
    for d in ["blend", "ref", "cyc_optix", "cyc_oidn", "anim", "sheets"] + [f"nb_{x}" for x in nb_dens]:
        (out / d).mkdir(parents=True, exist_ok=True)
    res_path = out / "results.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}

    def save():
        res_path.write_text(json.dumps(res, indent=1))

    env = dict(os.environ)
    if "export" in stages:
        for s in scenes:
            sh([HB, "eval", STILLS[s], "--blend", out / "blend" / f"{s}.blend", "-W", W, "-H", H], env)
        sh([HB, "blender", "shutdown"], env)
        print("exported", flush=True)
    if "ref" in stages:
        for s in scenes:
            r = cycles(out / "blend" / f"{s}.blend", dict(out=str(out / "ref"), stem=s, w=W, h=H, denoiser="NONE",
                                                          adaptive=False, mode="still", spp=[a.ref_spp], runs=1))
            res.setdefault(s, {})["ref"] = r[0]
            print("ref", s, r[0]["first_ms"], flush=True)
            save()
    if "nbref" in stages:
        # NeoBlender's own converged image (no denoiser): the reference for "error against its own answer".
        (out / "nbref").mkdir(exist_ok=True)
        for s in scenes:
            txt = sh([GB, "still", STILLS[s], W, H, a.ref_spp, 1, out / "nbref"], dict(env, DENOISE="0"))
            res.setdefault(s, {})["nbref"] = jsonl(txt)[0]
            print("nbref", s, round(res[s]["nbref"]["first_ms"]), flush=True)
            save()
    if "nb" in stages:
        for den in nb_dens:
            # Fixed sample counts (adaptive sampling off; stage nb_adapt sweeps it).
            e = dict(env, HB_DENOISER=den, NB_ADAPTIVE="0")
            for s in scenes:
                txt = sh([GB, "still", STILLS[s], W, H, a.nb_spp, a.runs, out / f"nb_{den}"], e)
                res.setdefault(s, {})[f"nb_{den}"] = jsonl(txt)
                print(f"nb_{den}", s, [round(r["warm_ms"], 1) for r in res[s][f"nb_{den}"]], flush=True)
                save()
    if "cycles" in stages:
        spps = [int(x) for x in a.cyc_spp.split(",")]
        for s in scenes:
            for den, d in [("OPTIX", "cyc_optix"), ("OPENIMAGEDENOISE", "cyc_oidn")]:
                r = cycles(out / "blend" / f"{s}.blend", dict(out=str(out / d), stem=s, w=W, h=H, denoiser=den,
                                                              adaptive=True, mode="still", spp=spps, runs=a.runs))
                if a.append:
                    keep = [x for x in res.setdefault(s, {}).get(d, []) if x["spp"] not in spps]
                    r = sorted(keep + r, key=lambda x: x["spp"])
                res.setdefault(s, {})[d] = r
                print(d, s, [round(x["warm_ms"], 1) for x in r], flush=True)
                save()
    if "nb_adapt" in stages:
        for den in a.nb_adapt_denoisers.split(","):
            for thr in a.nb_adapt.split(","):
                key = f"nb_{den}_a{thr}"
                (out / key).mkdir(exist_ok=True)
                e = dict(env, HB_DENOISER=den, NB_ADAPTIVE=thr, HB_DEBUG="1")
                for s in scenes:
                    txt = sh([GB, "still", STILLS[s], W, H, a.nb_adapt_spp, a.runs, out / key], e)
                    res.setdefault(s, {})[key] = jsonl(txt)
                    print(key, s, [round(r["warm_ms"], 1) for r in res[s][key]], flush=True)
                    save()
    if "cyc_adapt" in stages:
        spps = [int(x) for x in a.cyc_adapt_spp.split(",")]
        for thr in a.cyc_adapt.split(","):
            for s in scenes:
                for den, d in [("OPTIX", "cyc_optix"), ("OPENIMAGEDENOISE", "cyc_oidn")]:
                    key = f"{d}_a{thr}"
                    (out / key).mkdir(exist_ok=True)
                    r = cycles(out / "blend" / f"{s}.blend", dict(out=str(out / key), stem=s, w=W, h=H, denoiser=den,
                                                                  adaptive=True, threshold=float(thr), mode="still",
                                                                  spp=spps, runs=a.runs))
                    res.setdefault(s, {})[key] = r
                    print(key, s, [round(x["warm_ms"], 1) for x in r], flush=True)
                    save()
    if "anim" in stages or "anim_nb" in stages:
        for s in ANIMS:
            if s not in scenes:
                continue
            ad = out / "anim" / s
            ad.mkdir(parents=True, exist_ok=True)
            blend = out / "blend" / f"{s}.blend"
            rec = res.setdefault(s, {}).setdefault("anim", {})
            if "ref" not in rec:
                (ad / "ref").mkdir(exist_ok=True)
                rec["ref"] = cycles(blend, dict(out=str(ad / "ref"), stem=s, w=W, h=H, denoiser="NONE", adaptive=False,
                                                mode="anim", spp=a.anim_ref_spp, every=a.every, only_every=True))[0]
                save()
            if "nbref" not in rec:
                # NeoBlender's own converged frames (no denoiser, no temporal filter) for the own-reference view.
                txt = sh([GB, "anim", STILLS[s], W, H, a.anim_ref_spp, ad / "nbref", a.every],
                         dict(env, DENOISE="0", TEMPORAL="0", ONLY_EVERY="1"))
                rec["nbref"] = jsonl(txt)[0]
                save()
            for spp in [int(x) for x in a.anim_nb_spp.split(",") if x]:
                for den in nb_dens:
                    for temporal in a.anim_temporal.split(","):
                        key = f"nb_{den}_{spp}" + ("" if temporal == "1" else "_notemporal")
                        d = ad / key
                        txt = sh([GB, "anim", STILLS[s], W, H, spp, d, a.every],
                                 dict(env, HB_DENOISER=den, TEMPORAL=temporal))
                        rec[key] = jsonl(txt)[0]
                        rec[key]["temporal"] = temporal == "1"
                        print("anim nb", key, s, rec[key]["total_ms"], flush=True)
                        save()
            for spp in [int(x) for x in a.anim_cyc_spp.split(",") if x] if "anim" in stages else []:
                for den in ["OPTIX", "OPENIMAGEDENOISE"]:
                    d = ad / f"cyc_{den.lower()}_{spp}"
                    d.mkdir(exist_ok=True)
                    rec[f"cyc_{den.lower()}_{spp}"] = cycles(blend, dict(out=str(d), stem=s, w=W, h=H, denoiser=den,
                                                                       adaptive=True, mode="anim", spp=spp,
                                                                       every=a.every))[0]
                    print("anim cycles", s, den, spp, rec[f"cyc_{den.lower()}_{spp}"]["total_render_ms"], flush=True)
                    save()
    if "report" in stages:
        report(out, res, scenes, a)
        save()


def time_for(target, curves):
    """Fastest (ms, exact, config, spp) reaching PSNR `target` over several (time, psnr, spp) curves, interpolating in
    log time within each configuration's own sample sweep."""
    best = None
    for name, pts in curves.items():
        pts = sorted(pts)
        cands = []
        for (t0, p0, s0), (t1, p1, s1) in zip(pts, pts[1:]):
            if p0 < target <= p1:
                f = (target - p0) / (p1 - p0)
                cands.append((math.exp(math.log(t0) + f * (math.log(t1) - math.log(t0))), True, f"{s0}-{s1}"))
        cands += [(t, True, str(sp)) for t, p, sp in pts if p >= target]
        if pts and target < min(p for _, p, _ in pts):
            cands = [(min(t for t, _, _ in pts), None, str(pts[0][2]))]
        for t, exact, sp in cands:
            if best is None or t < best[0]:
                best = (t, exact, name, sp)
    if best is None:
        allp = [(t, p, n) for n, pts in curves.items() for t, p, _ in pts]
        t, _, n = max(allp, key=lambda x: x[1]) if allp else (0, 0, "-")
        return t, False, n, "max"
    return best


def time_measured(target, curves):
    """Fastest *measured* point reaching PSNR `target`, no interpolation: (ms, status, config, spp). status True: a
    lower sample count of the same configuration was measured below the target, so this is where it crosses; None: the
    configuration's cheapest point is already above it (the true crossing is no slower: an upper bound on the time);
    False: no point reaches it (the best point's time: a lower bound)."""
    best = None
    for name, pts in curves.items():
        pts = sorted(pts)
        for i, (t, p, sp) in enumerate(pts):
            if p >= target:
                status = True if any(pp < target for _, pp, _ in pts[:i]) else None
                if best is None or t < best[0]:
                    best = (t, status, name, str(sp))
                break
    if best is None:
        allp = [(t, p, n, sp) for n, pts in curves.items() for t, p, sp in pts]
        t, _, n, sp = max(allp, key=lambda x: x[1]) if allp else (0, 0, "-", "-")
        return t, False, n, str(sp)
    return best


def mark_ratio(nb_status, cyc_status):
    """Bound on the speed-up Cycles/NeoBlender from both sides' measured crossings (see time_measured)."""
    upper = cyc_status is None or nb_status is False
    lower = nb_status is None or cyc_status is False
    return "~" if upper and lower else ("≤ " if upper else ("≥ " if lower else ""))


def outliers(img, ref, level=24):
    """Pixels whose 8-bit error exceeds `level` in any channel (left-over fireflies / missing caustics)."""
    a = np.asarray(Image.open(img).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(ref).convert("RGB"), dtype=np.int16)
    return int((np.abs(a - b).max(axis=2) > level).sum())


def tier_table(r, s, lines, a, summary):
    """Quality tiers = NeoBlender's own-reference PSNR at the fixed sample counts `a.tiers` (OptiX denoiser); for each,
    the fastest configuration of each renderer (fixed or adaptive, any denoiser) that reaches it."""
    own_nb = r["nbref"]["png"]
    nb_curves, cyc_curves = {}, {}
    for k in r:
        if k.startswith("nb_") and isinstance(r[k], list):
            nb_curves[k[3:]] = [(q["warm_ms"], metrics(q["png"], own_nb)["psnr"], q["spp"]) for q in r[k]]
        if k.startswith("cyc_") and isinstance(r[k], list):
            cyc_curves[k[4:]] = [(q["warm_ms"], q["psnr"], q["spp"]) for q in r[k]]
    fixed = {q["spp"]: q for q in r.get("nb_optix", [])}
    lines.append("\nQuality tiers (own references; each renderer's fastest configuration reaching the tier):\n")
    lines.append("| tier | target PSNR | NeoBlender ms (config, spp) | Cycles ms (config, spp) | speed-up | "
                 "NB outlier px (fixed / chosen) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    rows = []
    for tier in [int(x) for x in a.tiers.split(",")]:
        q = fixed.get(tier)
        if not q:
            continue
        target = metrics(q["png"], own_nb)["psnr"]
        tn, en, cn, sn = time_for(target, nb_curves)
        tc, ec, cc, sc = time_for(target, cyc_curves)
        x = tc / tn if tn > 0 else 0
        chosen = next((qq for qq in r.get(f"nb_{cn}", []) if str(qq["spp"]) == sn.split("-")[-1]), q)
        o_fixed, o_chosen = outliers(q["png"], own_nb), outliers(chosen["png"], own_nb)
        rows.append(dict(tier=tier, target=round(target, 3), nb_ms=round(tn, 1), nb_cfg=cn, nb_spp=sn,
                         cyc_ms=round(tc, 1), cyc_cfg=cc, cyc_spp=sc, speedup=round(x, 2), cyc_exact=ec,
                         outliers_fixed=o_fixed, outliers_chosen=o_chosen))
        lines.append(f"| {tier} spp | {target:.2f} | {tn:.1f} ({cn}, {sn}) | {mark_t(ec)}{tc:.0f} ({cc}, {sc}) | "
                     f"{mark_x(ec)}{x:.1f}× | {o_fixed} / {o_chosen} |")
    r["tiers"] = rows
    summary.setdefault("tiers", {})[s] = rows


def report(out, res, scenes, a):
    lines = ["# NeoBlender NVIDIA vs Cycles (same GPU, equal quality)\n"]
    summary = {}
    for s in scenes:
        r = res.get(s, {})
        nbk = [k for k in r if k.startswith("nb_")]
        if "ref" not in r or not nbk:
            continue
        ref = r["ref"]["png"]
        for k in nbk:
            for row in r[k]:
                row.update(metrics(row["png"], ref))
        for d in [k for k in r if k.startswith("cyc_") and isinstance(r[k], list)]:
            for row in r[d]:
                row.update(metrics(row["png"], ref))
        curves = {d: [(row["warm_ms"], row["psnr"]) for row in r.get(d, [])] for d in ["cyc_optix", "cyc_oidn"]}
        best_curve = curves["cyc_optix"] + curves["cyc_oidn"]
        lines.append(f"\n## {s} ({r['ref']['w']}x{r['ref']['h']}, reference: Cycles {r['ref']['spp']} spp, "
                     f"{r['ref']['first_ms'] / 1000:.1f} s)\n")
        lines.append("| NeoBlender (denoiser) spp | NB warm ms | NB PSNR / SSIM | Cycles ms for same PSNR | speed-up |")
        lines.append("|---:|---:|---:|---:|---:|")
        sp = []
        for k in nbk:
            for row in r[k]:
                t, exact = cycles_time_for(row["psnr"], best_curve) if best_curve else (0, False)
                x = t / row["warm_ms"] if row["warm_ms"] > 0 else 0
                row["cycles_equal_ms"] = round(t, 1)
                row["speedup"] = round(x, 2)
                row["speedup_exact"] = exact
                sp.append((k, row["spp"], x, exact))
                lines.append(f"| {k[3:]} {row['spp']} | {row['warm_ms']:.1f} | {row['psnr']:.2f} / {row['ssim']:.4f} | "
                             f"{mark_t(exact)}{t:.0f} | {mark_x(exact)}{x:.1f}× |")
        lines.append("\n| Cycles spp | OptiX-denoise ms | PSNR | OIDN-GPU ms | PSNR |")
        lines.append("|---:|---:|---:|---:|---:|")
        for o, i in zip(r.get("cyc_optix", []), r.get("cyc_oidn", [])):
            lines.append(f"| {o['spp']} | {o['warm_ms']:.1f} | {o['psnr']:.2f} | {i['warm_ms']:.1f} | {i['psnr']:.2f} |")
        summary[s] = sp
        if "nbref" in r:
            # Error against each renderer's own converged image: denoised-noise efficiency only.
            own_ref_nb = r["nbref"]["png"]
            own = {}
            for k in nbk:
                own[k] = [(row["warm_ms"], metrics(row["png"], own_ref_nb)["psnr"], row["spp"]) for row in r[k]]
            cyc_own = []
            for d in ["cyc_optix", "cyc_oidn"]:
                cyc_own += [(row["warm_ms"], row["psnr"]) for row in r.get(d, [])]
            r["own_speedup"] = []
            lines.append("\nOwn-reference view (NeoBlender vs NeoBlender 16384 spp raw, Cycles vs Cycles 16384 spp raw):\n")
            lines.append("| NeoBlender (denoiser) spp | NB ms | NB PSNR (own ref) | Cycles ms for same PSNR (own ref) | speed-up |")
            lines.append("|---:|---:|---:|---:|---:|")
            for k in nbk:
                for t_nb, p_nb, spp in own[k]:
                    t, exact = cycles_time_for(p_nb, cyc_own) if cyc_own else (0, False)
                    x = t / t_nb if t_nb > 0 else 0
                    r.setdefault("own_speedup", []).append([k, spp, t_nb, p_nb, t, x, exact])
                    lines.append(f"| {k[3:]} {spp} | {t_nb:.1f} | {p_nb:.2f} | {mark_t(exact)}{t:.0f} | "
                                 f"{mark_x(exact)}{x:.1f}× |")
            bias = metrics(own_ref_nb, ref)
            lines.append(f"\nLook difference between the two converged images (NeoBlender {r['nbref']['spp']} spp vs Cycles "
                         f"{r['ref']['spp']} spp): PSNR {bias['psnr']:.2f} dB, SSIM {bias['ssim']:.4f}.")
        if "nbref" in r:
            tier_table(r, s, lines, a, summary)
        # Contact sheet. Row 1: both converged references and their look difference. Row 2: NeoBlender at 8 spp
        # (or nearest), Cycles at the same quality (own-reference PSNR) and Cycles at the same time. Row 3: errors.
        cy_all = [q for k in r if k.startswith("cyc_") for q in r[k]]
        if cy_all and "nbref" in r:
            tw = 640
            own_nb = r["nbref"]["png"]
            best = max(nbk, key=lambda k: sum(metrics(q["png"], own_nb)["psnr"] for q in r[k]))
            nb = min(r[best], key=lambda q: abs(q["spp"] - 8))
            nb_p = metrics(nb["png"], own_nb)["psnr"]
            above = [q for q in cy_all if q["psnr"] >= nb_p]
            cy_q = min(above, key=lambda q: q["warm_ms"]) if above else max(cy_all, key=lambda q: q["psnr"])
            cy_t = min(cy_all, key=lambda q: abs(q["warm_ms"] - nb["warm_ms"]))
            look = metrics(own_nb, ref)
            t1 = tile(ref, f"Cycles reference {r['ref']['spp']} spp", f"{r['ref']['first_ms'] / 1000:.1f} s, no denoiser", tw)
            t2 = tile(own_nb, f"NeoBlender reference {r['nbref']['spp']} spp",
                      f"{r['nbref']['first_ms'] / 1000:.1f} s, no denoiser", tw)
            t3 = err_tile(own_nb, ref, f"Look difference NB vs Cycles: {look['psnr']:.1f} dB", tw)
            t4 = tile(nb["png"], f"NeoBlender {nb['spp']} spp + {nb['denoiser']}",
                      f"{nb['warm_ms']:.1f} ms · {nb_p:.2f} dB vs own ref", tw)
            t5 = tile(cy_q["png"], f"Cycles {cy_q['spp']} spp + {cy_q['denoiser']} (same quality)",
                      f"{cy_q['warm_ms']:.1f} ms · {cy_q['psnr']:.2f} dB vs own ref", tw)
            t6 = tile(cy_t["png"], f"Cycles {cy_t['spp']} spp + {cy_t['denoiser']} (same time)",
                      f"{cy_t['warm_ms']:.1f} ms · {cy_t['psnr']:.2f} dB vs own ref", tw)
            t7 = err_tile(nb["png"], own_nb, "NeoBlender error vs own ref", tw)
            t8 = err_tile(cy_q["png"], ref, "Cycles (same quality) error vs own ref", tw)
            t9 = err_tile(cy_t["png"], ref, "Cycles (same time) error vs own ref", tw)
            sheet([t1, t2, t3, t4, t5, t6, t7, t8, t9], 3, out / "sheets" / f"{s}_compare.png")
    # animations
    for s in ANIMS:
        rec = res.get(s, {}).get("anim")
        if not rec or "ref" not in rec:
            continue
        ad = out / "anim" / s
        lines.append(f"\n## Animation {s}: {rec['ref']['frames']} frames, quality on every {a.every}th frame vs Cycles "
                     f"{rec['ref']['spp']} spp\n")
        lines.append("| renderer | spp | total ms (all frames) | ms / frame | mean PSNR |")
        lines.append("|---|---:|---:|---:|---:|")
        refs = sorted((ad / "ref").glob(f"{s}_cycles_f*.png"))
        lines[-2] = "| renderer | spp | total ms (all frames) | ms / frame | mean PSNR vs Cycles ref | mean PSNR vs own ref |"
        lines[-1] = "|---|---:|---:|---:|---:|---:|"
        for k, v in rec.items():
            if k in ("ref", "nbref"):
                continue
            d = ad / k
            ps, po = [], []
            for rp in refs:
                fnum = rp.stem.split("_f")[-1]
                cand = list(d.glob(f"*_f{fnum}.png"))
                if cand:
                    ps.append(metrics(cand[0], rp)["psnr"])
                    own = rp if not k.startswith("nb") else (ad / "nbref" / f"{s}_f{fnum}.png")
                    if own.exists():
                        po.append(metrics(cand[0], own)["psnr"])
            v["mean_psnr"] = round(float(np.mean(ps)), 3) if ps else None
            v["mean_psnr_own"] = round(float(np.mean(po)), 3) if po else None
            total = v.get("total_ms", v.get("total_render_ms"))
            per = total / max(v["frames"], 1)
            v["ms_per_frame"] = per
            name = (f"NeoBlender {k.split('_')[1]}" + ("" if v.get("temporal", True) else " (no temporal filter)")
                    if k.startswith("nb") else "Cycles " + v["denoiser"])
            lines.append(f"| {name} | {v['spp']} | {total:.0f} | {per:.1f} | {v['mean_psnr']} | {v['mean_psnr_own']} |")
        # Equal-quality speed for animation: Cycles ms/frame at the same own-reference PSNR (best of its denoisers).
        cyc = [(v["ms_per_frame"], v["mean_psnr_own"]) for k, v in rec.items() if k.startswith("cyc") and v.get("mean_psnr_own")]
        if cyc:
            lines.append("\n| NeoBlender run | ms / frame | PSNR (own ref) | Cycles ms / frame for same PSNR | speed-up |")
            lines.append("|---|---:|---:|---:|---:|")
            for k, v in sorted(rec.items()):
                if not k.startswith("nb_") or k == "nbref" or not v.get("mean_psnr_own"):
                    continue
                t, exact = cycles_time_for(v["mean_psnr_own"], cyc)
                x = t / v["ms_per_frame"]
                v["speedup_own"] = round(x, 2)
                lines.append(f"| {k[3:]} | {v['ms_per_frame']:.1f} | {v['mean_psnr_own']:.2f} | {mark_t(exact)}{t:.0f} | "
                             f"{mark_x(exact)}{x:.1f}× |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())

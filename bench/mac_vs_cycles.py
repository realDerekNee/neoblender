#!/usr/bin/env python3
"""NeoBlender (Metal) vs Blender Cycles (Metal) on the same Mac, at equal quality.

Same protocol as bench/nvidia_vs_cycles.py (that file is the NVIDIA lane's and stays untouched; this one reuses its
helpers): every scene is exported once to .blend; NeoBlender renders through the in-process `gpu_bench` example
(warm, like `neoblender serve` / `mcp`), Cycles inside one persistent Blender process with persistent data on
(bench/cycles_gpu_bench.py, device METAL, MetalRT as Blender's default). Quality = PSNR of the 8-bit AgX images
against each renderer's OWN converged raw image (16384 spp, no denoiser, no adaptive sampling).

Quality tiers: the own-reference PSNR NeoBlender reaches with its default settings at 4 / 16 / 128 fixed samples.
For each tier, each renderer's fastest configuration reaching it (fixed sample counts or adaptive sampling, any of
its denoisers), with log-time interpolation inside each configuration's sweep.

  cargo build --release -p neoblender-cli --bin neoblender
  cargo build --release -p neoblender-render --example gpu_bench
  python3 bench/mac_vs_cycles.py --out DIR --stages export,ref,nbref,nb,nb_adapt,cycles,cyc_adapt,report

Stages can be re-run independently; results accumulate in DIR/results.json. Timing stages (nb, nb_adapt, cycles,
cyc_adapt) want an otherwise idle machine; `ref` / `nbref` only measure quality.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nvidia_vs_cycles as nv  # noqa: E402  (shared helpers: metrics, tiles, interpolation)

ROOT = nv.ROOT
HB, GB = nv.HB, nv.GB
STILLS = nv.STILLS


def retry(fn, what, tries=3):
    """GPU resets caused by other processes on a shared Mac discard in-flight command buffers ("innocent victim");
    retry a failed render instead of losing the whole stage."""
    for k in range(tries):
        try:
            return fn()
        except RuntimeError as e:
            print(f"retry {what} ({k + 1}/{tries}): {str(e).splitlines()[0][:160]}", flush=True)
            if k == tries - 1:
                raise
            time.sleep(10)


def metal_run(cmd, env=None):
    """Report the actual fault first: retry() prints only the first line."""
    def fault(text):
        for line in text.splitlines():
            if "nb: Metal retry " in line or "GPU benchmark failed before CPU fallback" in line:
                return line.strip()
        return None

    try:
        text = nv.sh(cmd, env)
    except RuntimeError as exc:
        reason = fault(str(exc))
        if reason:
            raise RuntimeError(reason) from exc
        raise
    reason = fault(text)
    if reason:
        raise RuntimeError(reason)
    try:
        rows = nv.jsonl(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError("malformed Metal benchmark result") from exc
    if not rows:
        raise RuntimeError("empty Metal benchmark result")
    for row in rows:
        if row.get("device") != "metal":
            raise RuntimeError(f"expected Metal, got {row.get('device')} at {row.get('spp')} spp")
    if len(cmd) >= 6 and cmd[1] == "still":
        expected = [(int(cmd[3]), int(cmd[4]), int(n)) for n in str(cmd[5]).split(",")]
        actual = [(r.get("w"), r.get("h"), r.get("spp")) for r in rows]
        if actual != expected:
            raise RuntimeError(f"wrong Metal sweep rows: {actual}, wanted {expected}")
    return text


def cycles_rows(cmd):
    """A Blender run's CYCLESJSON rows; none (a script error, e.g. rejected chunks after a GPU reset) raises with
    Blender's last lines, so `retry` runs it again (finished chunks are kept)."""
    text = nv.sh(cmd)
    rows = nv.jsonl(text, "CYCLESJSON ")
    if not rows:
        raise RuntimeError("no CYCLESJSON from Blender: " + "\n".join(text.splitlines()[-8:]))
    return rows


def metal_image(row, w, h):
    return (row.get("device") == "metal" and row.get("w") == w and row.get("h") == h
            and isinstance(row.get("png"), str) and Path(row["png"]).is_file())


def raw_reference(row, w, h, spp):
    return row.get("spp") == spp and row.get("denoise") is False and metal_image(row, w, h)


def validate_cached_metal(scene, record):
    """A report-only invocation must not re-admit stale CPU fallbacks."""
    ref = record["ref"]
    w, h = ref["w"], ref["h"]
    if not raw_reference(record["nbref"], w, h, ref["spp"]):
        raise RuntimeError(f"{scene}: need a matching raw Metal reference, rerun nbref")
    for key, rows in record.items():
        if key.startswith("nb_") and isinstance(rows, list):
            for row in rows:
                if not metal_image(row, w, h):
                    raise RuntimeError(f"{scene}: invalid cached Metal image in {key} at {row.get('spp')} spp")


def nb_env(env, den, adaptive="0"):
    e = dict(env, NB_ADAPTIVE=adaptive, BENCH_DEVICE="gpu", BENCH_REQUIRE_GPU="1")
    e.pop("HB_DENOISER", None)
    e.pop("NB_DENOISER", None)
    if den != "auto":
        e["HB_DENOISER"] = den
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", default="export,ref,nbref,nb,nb_adapt,cycles,cyc_adapt,report")
    ap.add_argument("--scenes", default=",".join(STILLS))
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--ref-spp", type=int, default=16384)
    ap.add_argument("--ref-chunk", type=int, default=1024)
    ap.add_argument("--nb-spp", default="1,2,4,8,16,32,64,128,256")
    ap.add_argument("--nb-denoisers", default="auto,metal-nn,oidn,quality")
    ap.add_argument("--nb-adapt", default="0.01,0.02,0.05")
    ap.add_argument("--nb-adapt-spp", default="96,128,192,256,512")
    ap.add_argument("--nb-adapt-denoisers", default="auto")
    ap.add_argument("--cyc-device", default="METAL")
    ap.add_argument("--cyc-denoisers", default="OPENIMAGEDENOISE")
    ap.add_argument("--cyc-spp", default="1,2,4,8,16,32,64,128,256,512,1024")
    ap.add_argument("--cyc-adapt", default="0.02,0.05")
    ap.add_argument("--cyc-adapt-spp", default="128,256,512,1024")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--tiers", default="4,16,128")
    ap.add_argument("--tier-config", default="auto", help="NeoBlender denoiser whose fixed-spp PSNR defines a tier")
    a = ap.parse_args()
    out = Path(a.out)
    stages = set(a.stages.split(","))
    scenes = a.scenes.split(",")
    W, H = a.w, a.h
    for d in ["blend", "ref", "nbref", "sheets"]:
        (out / d).mkdir(parents=True, exist_ok=True)
    res_path = out / "results.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}

    def save():
        res_path.write_text(json.dumps(res, indent=1))

    env = dict(os.environ)
    cyc_dens = [(d, "cyc_" + d.lower()) for d in a.cyc_denoisers.split(",")]
    if "export" in stages:
        for s in scenes:
            nv.sh([HB, "eval", STILLS[s], "--blend", out / "blend" / f"{s}.blend", "-W", W, "-H", H], env)
        nv.sh([HB, "blender", "shutdown"], env)
        print("exported", flush=True)
    if "ref" in stages:
        for s in scenes:
            if res.get(s, {}).get("ref", {}).get("spp") == a.ref_spp and "redo" not in stages:
                continue
            # Chunked + resumable (bench/cycles_ref_chunked.py): a GPU reset caused by another process only loses
            # one chunk, and timing runs can pause it between chunks via DIR/PAUSE.
            png = out / "ref" / f"{s}_cycles_{a.ref_spp}spp.png"
            job = dict(out=str(png), w=W, h=H, spp=a.ref_spp, chunk=a.ref_chunk, device=a.cyc_device,
                       work=str(out / "ref_chunks" / s), pause_file=str(out / "PAUSE"))
            r = retry(lambda: cycles_rows([nv.BLENDER, "-b", "--python-exit-code", "1", out / "blend" / f"{s}.blend",
                                           "--python", ROOT / "bench" / "cycles_ref_chunked.py", "--",
                                           json.dumps(job)]), f"ref {s}", tries=6)
            res.setdefault(s, {})["ref"] = r[0]
            print("ref", s, round(r[0]["first_ms"]), flush=True)
            save()
    if "nbref" in stages:
        for s in scenes:
            prior = res.get(s, {}).get("nbref", {})
            if raw_reference(prior, W, H, a.ref_spp) and "redo" not in stages:
                continue
            txt = retry(lambda: metal_run([GB, "still", STILLS[s], W, H, a.ref_spp, 1, out / "nbref"],
                                      dict(nb_env(env, "auto"), DENOISE="0")), f"nbref {s}")
            res.setdefault(s, {})["nbref"] = nv.jsonl(txt)[0]
            print("nbref", s, round(res[s]["nbref"]["first_ms"]), flush=True)
            save()
    if "nb" in stages:
        for den in a.nb_denoisers.split(","):
            key = f"nb_{den}"
            (out / key).mkdir(exist_ok=True)
            for s in scenes:
                txt = retry(lambda: metal_run([GB, "still", STILLS[s], W, H, a.nb_spp, a.runs, out / key],
                                          nb_env(env, den)), f"{key} {s}")
                res.setdefault(s, {})[key] = nv.jsonl(txt)
                print(key, s, [round(r["warm_ms"], 1) for r in res[s][key]], flush=True)
                save()
    if "nb_adapt" in stages:
        for den in a.nb_adapt_denoisers.split(","):
            for thr in a.nb_adapt.split(","):
                key = f"nb_{den}_a{thr}"
                (out / key).mkdir(exist_ok=True)
                for s in scenes:
                    txt = retry(lambda: metal_run([GB, "still", STILLS[s], W, H, a.nb_adapt_spp, a.runs, out / key],
                                              nb_env(env, den, thr)), f"{key} {s}")
                    res.setdefault(s, {})[key] = nv.jsonl(txt)
                    print(key, s, [round(r["warm_ms"], 1) for r in res[s][key]], flush=True)
                    save()
    def cyc_sweep(s, den, key, spps, extra):
        """One Blender run per sample count (persistent data within it): a GPU reset caused by another process
        only loses that point, and finished points are kept (resume)."""
        (out / key).mkdir(exist_ok=True)
        have = {x["spp"]: x for x in res.setdefault(s, {}).get(key, [])}
        for spp in spps:
            if spp in have and "redo" not in stages:
                continue
            # dither 0: the chunked references are undithered float averages (bench/cycles_ref_chunked.py).
            job = dict(out=str(out / key), stem=s, w=W, h=H, denoiser=den, device=a.cyc_device, adaptive=True,
                       mode="still", spp=[spp], runs=a.runs, dither=0, **extra)
            r = retry(lambda: nv.cycles(out / "blend" / f"{s}.blend", job), f"{key} {s} {spp}", tries=6)
            have[spp] = r[0]
            res[s][key] = [have[k] for k in sorted(have)]
            save()
        print(key, s, [round(x["warm_ms"], 1) for x in res[s][key]], flush=True)

    if "cycles" in stages:
        for s in scenes:
            for den, d in cyc_dens:
                cyc_sweep(s, den, d, [int(x) for x in a.cyc_spp.split(",")], {})
    if "cyc_adapt" in stages:
        for thr in a.cyc_adapt.split(","):
            for s in scenes:
                for den, d in cyc_dens:
                    cyc_sweep(s, den, f"{d}_a{thr}", [int(x) for x in a.cyc_adapt_spp.split(",")],
                              {"threshold": float(thr)})
    if "report" in stages:
        report(out, res, scenes, a)
        save()


def report(out, res, scenes, a):
    lines = ["# NeoBlender Metal vs Cycles Metal (same Mac, equal quality)\n",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Errors are against each renderer's own "
             f"{a.ref_spp}-spp raw image; times are warm in-process (NeoBlender) / persistent-data Blender (Cycles).\n"]
    summary = {}
    for s in scenes:
        r = res.get(s, {})
        if "nbref" not in r or "ref" not in r:
            continue
        validate_cached_metal(s, r)
        own_nb, own_cy = r["nbref"]["png"], r["ref"]["png"]
        nb_curves, cy_curves = {}, {}
        for k, v in r.items():
            if not isinstance(v, list):
                continue
            if k.startswith("nb_"):
                for q in v:
                    q["psnr_own"] = nv.metrics(q["png"], own_nb)["psnr"]
                nb_curves[k[3:]] = [(q["warm_ms"], q["psnr_own"], q["spp"]) for q in v]
            elif k.startswith("cyc_"):
                for q in v:
                    q["psnr_own"] = nv.metrics(q["png"], own_cy)["psnr"]
                cy_curves[k[4:]] = [(q["warm_ms"], q["psnr_own"], q["spp"]) for q in v]
        look = nv.metrics(own_nb, own_cy)
        lines.append(f"\n## {s} ({r['ref']['w']}x{r['ref']['h']}; Cycles ref {r['ref']['first_ms'] / 1000:.1f} s, "
                     f"NeoBlender ref {r['nbref']['first_ms'] / 1000:.1f} s; converged look difference "
                     f"{look['psnr']:.2f} dB, SSIM {look['ssim']:.4f})\n")
        lines.append("| config | spp: ms / PSNR (own ref) |")
        lines.append("|---|---|")
        for name, pts in sorted(nb_curves.items()):
            lines.append(f"| NB {name} | " + " · ".join(f"{sp}: {t:.1f} / {p:.2f}" for t, p, sp in pts) + " |")
        for name, pts in sorted(cy_curves.items()):
            lines.append(f"| Cycles {name} | " + " · ".join(f"{sp}: {t:.0f} / {p:.2f}" for t, p, sp in pts) + " |")
        fixed = {q["spp"]: q for q in r.get(f"nb_{a.tier_config}", [])}
        lines.append("\nSpeed-ups below use only measured points that reach the target (no interpolation): ≤ / ≥ mark "
                     "a bound where a side's cheapest measured point is already over the target or none reaches it. "
                     "The log-time interpolated estimate is shown for reference.\n")
        lines.append("| tier | target PSNR | NeoBlender ms (config, spp) | Cycles ms (config, spp) | speed-up (measured) | "
                     "interpolated | NB outlier px (fixed / chosen) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        rows = []
        for tier in [int(x) for x in a.tiers.split(",")]:
            q = fixed.get(tier)
            if not q:
                continue
            target = q["psnr_own"]
            tn, en, cn, sn = nv.time_for(target, nb_curves)
            tc, ec, cc, sc = nv.time_for(target, cy_curves)
            x = tc / tn if tn > 0 else 0
            mtn, men, mcn, msn = nv.time_measured(target, nb_curves)
            mtc, mec, mcc, msc = nv.time_measured(target, cy_curves)
            mx = mtc / mtn if mtn > 0 else 0
            mk = nv.mark_ratio(men, mec)
            chosen = next((qq for qq in r.get(f"nb_{cn}", []) if str(qq["spp"]) == sn.split("-")[-1]), q)
            o_fixed, o_chosen = nv.outliers(q["png"], own_nb), nv.outliers(chosen["png"], own_nb)
            rows.append(dict(tier=tier, target=round(target, 3), nb_ms=round(tn, 1), nb_cfg=cn, nb_spp=sn,
                             cyc_ms=round(tc, 1), cyc_cfg=cc, cyc_spp=sc, speedup=round(x, 2), cyc_exact=ec,
                             measured=dict(nb_ms=round(mtn, 1), nb_cfg=mcn, nb_spp=msn, nb_status=men,
                                           cyc_ms=round(mtc, 1), cyc_cfg=mcc, cyc_spp=msc, cyc_status=mec,
                                           speedup=round(mx, 2), mark=mk.strip()),
                             outliers_fixed=o_fixed, outliers_chosen=o_chosen))
            lines.append(f"| {tier} spp | {target:.2f} | {mtn:.1f} ({mcn}, {msn}) | {mtc:.0f} ({mcc}, {msc}) | "
                         f"{mk}{mx:.2f}× | {nv.mark_x(ec)}{x:.2f}× | {o_fixed} / {o_chosen} |")
        r["tiers"] = rows
        summary[s] = rows
        # Contact sheet: references + look difference; NB at the 16-spp tier vs Cycles same quality / same time.
        cy_all = [q for k in r if k.startswith("cyc_") and isinstance(r[k], list) for q in r[k]]
        if cy_all and fixed:
            tw = 640
            nb = fixed.get(16) or next(iter(fixed.values()))
            above = [q for q in cy_all if q["psnr_own"] >= nb["psnr_own"]]
            cy_q = min(above, key=lambda q: q["warm_ms"]) if above else max(cy_all, key=lambda q: q["psnr_own"])
            cy_t = min(cy_all, key=lambda q: abs(q["warm_ms"] - nb["warm_ms"]))
            tiles = [
                nv.tile(own_cy, f"Cycles reference {r['ref']['spp']} spp", f"{r['ref']['first_ms'] / 1000:.1f} s", tw),
                nv.tile(own_nb, f"NeoBlender reference {r['nbref']['spp']} spp",
                        f"{r['nbref']['first_ms'] / 1000:.1f} s", tw),
                nv.err_tile(own_nb, own_cy, f"Look difference NB vs Cycles: {look['psnr']:.1f} dB", tw),
                nv.tile(nb["png"], f"NeoBlender {nb['spp']} spp + {nb['denoiser']}",
                        f"{nb['warm_ms']:.1f} ms · {nb['psnr_own']:.2f} dB vs own ref", tw),
                nv.tile(cy_q["png"], f"Cycles {cy_q['spp']} spp + {cy_q['denoiser']} (same quality)",
                        f"{cy_q['warm_ms']:.1f} ms · {cy_q['psnr_own']:.2f} dB vs own ref", tw),
                nv.tile(cy_t["png"], f"Cycles {cy_t['spp']} spp + {cy_t['denoiser']} (same time)",
                        f"{cy_t['warm_ms']:.1f} ms · {cy_t['psnr_own']:.2f} dB vs own ref", tw),
                nv.err_tile(nb["png"], own_nb, "NeoBlender error vs own ref", tw),
                nv.err_tile(cy_q["png"], own_cy, "Cycles (same quality) error vs own ref", tw),
                nv.err_tile(cy_t["png"], own_cy, "Cycles (same time) error vs own ref", tw),
            ]
            nv.sheet(tiles, 3, out / "sheets" / f"{s}_compare.png")
    lines.append("\n## Summary (speed-up at equal quality, measured points only; interpolated in brackets)\n")
    lines.append("| scene | " + " | ".join(f"{t} spp tier" for t in a.tiers.split(",")) + " |")
    lines.append("|---|" + "---:|" * len(a.tiers.split(",")) + "")
    for s, rows in summary.items():
        lines.append(f"| {s} | " + " | ".join(
            f"{q['measured']['mark'] + ' ' if q['measured']['mark'] else ''}{q['measured']['speedup']:.2f}× "
            f"({nv.mark_x(q['cyc_exact'])}{q['speedup']:.2f}×)" for q in rows) + " |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines[-(len(summary) + 3):]))


if __name__ == "__main__":
    sys.exit(main())

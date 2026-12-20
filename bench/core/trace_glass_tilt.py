"""Independent CPU tests of biased branch proposals with exact throughput reweighting."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as cpu
from paired_pacing import save
from trace_amber_reference import blocks
from trace_closeup import stat
from trace_flux import refs
from trace_schedule import swap

WORK = pm.work / "glass-tilt-r8"
SEEDS = [1877, 7937, 16381]
RECT = {"base": (619, 393, 59, 69), "rim": (740, 565, 40, 155)}
VARIANTS = {
    "native": (0, 0, 0, 0),
    "split": (0, 0, 1, 1),
    "open": (0.375, 0.125, 0, 1),
    "tilt": (0.375, 0.125, 1, 1),
    "half": (0.5, 0.125, 1, 1),
    "third": (0.333, 0.0625, 1, 1),
    "soft": (0.2, 0.06, 1, 1),
    "equal": (0.5, 0.04, 1, 1),
}


def build():
    shutil.copytree(pm.work / "source-v143", WORK)
    lib = WORK / "crates/neoblender-render"
    p = lib / "src/pathtracer.rs"
    swap(
        p,
        "    let mut bounce: u32 = 0;",
        """    let mut bounce: u32 = 0;
    static CONFIG:std::sync::OnceLock<Vec<f32>>=std::sync::OnceLock::new();
    let config=CONFIG.get_or_init(||std::env::var("TILT").unwrap().split(',').map(|x|x.parse().unwrap()).collect());
    let mut interval=0.0f32;
    let mut cdf=0.0f32;""",
    )
    swap(
        p,
        "        // Russian roulette (Cycles: after min_bounce = 1)\n        if bounce > 1 {",
        """        let boundary=cl.n==1 && cl.lobes[0].kind==LobeKind::Glass && cl.lobes[0].alpha==0.0 && cl.lobes[0].eta!=1.0 && n_diff==0;
        if bounce>1 && !(boundary && config[3]>0.) {""",
    )
    swap(
        p,
        "        let u_bsdf = s.next4();",
        """        let mut u_bsdf = s.next4();
        let mut correction=1.0f32;
        if boundary {
            if interval < 1.0/1024.0 || config[2]==0. { interval=1.;cdf=u_bsdf[3]; }
            let layer=&cl.lobes[0];
            let (fr,_)=fresnel_dielectric(dot(wi,layer.n).clamp(0.,1.),layer.eta);
            let pr=fr/(fr+avg(scale(layer.tint_t,1.-fr))).max(1e-12);
            let q=if n_trans>=1 && n_gloss<2 && pr>0. && pr<1. {
                 pr.max(if backfacing { config[0] } else { config[1] })
            } else {pr};
            let reflect=cdf<q;
            let mass=if reflect {q} else {1.-q};
            correction=(if reflect {pr} else {1.-pr})/mass;
            cdf=((cdf-if reflect {0.} else {q})/mass).clamp(0.,0.99999994);
            interval*=mass;
            u_bsdf[3]=if reflect {0.} else {0.99999994};
            aov_tp=scale(aov_tp,correction);
        } else {interval=0.;}""",
    )
    swap(
        p,
        "        tp = mul(tp, scale(f, 1.0 / pdf));\n        if maxc(tp) <= 0.0 || !tp[0].is_finite()",
        """        tp = mul(tp, scale(f, correction / pdf));
        if maxc(tp) <= 0.0 || !tp[0].is_finite()""",
    )
    swap(
        p,
        "let stop = a.next_stop(done, spp);",
        "let stop=[8,16,32,48,64,96,128,256,512,1024].into_iter().find(|&n|n>done).unwrap().min(spp);",
    )
    swap(
        p,
        "done = stop;\n        if done < spp && a.is_check(done) {",
        """done=stop;
        {
           use std::io::Write;
           let file=std::path::PathBuf::from(std::env::var_os("PREFIX").unwrap()).join(stop.to_string());
           let mut dest=std::io::BufWriter::new(std::fs::File::create(file).unwrap());
           for p in &px {
             for v in [p.c,p.a,p.n].into_iter().flatten(){dest.write_all(&(v/done as f32).to_le_bytes()).unwrap();}
           }
           dest.flush().unwrap();
        }
        if false && done<spp && a.is_check(done) {""",
    )
    ex = lib / "examples/tilt148.rs"
    shutil.copyfile(ex.with_name("gpu_bench.rs"), ex)
    swap(
        ex,
        "neoblender_render::prepare_persistent();",
        "assert!(device==neoblender_render::RenderDevice::Cpu && !denoise);",
    )
    swap(
        ex,
        "                    samples: spp,",
        """                    samples: spp,
                    window:Some({let v:Vec<u32>=std::env::var("REGION").unwrap().split(',').map(|x|x.parse().unwrap()).collect();neoblender_render::PixelRect{x:v[0],y:v[1],w:v[2],h:v[3]}}),""",
    )
    cpu.BUILD = WORK
    shutil.copy2(cpu.build("tilt148"), WORK / "tilt")


def run(name, box, seed, k, variant, spp):
    base = WORK / f"{name}-{seed}-{k}"
    base.mkdir(exist_ok=True)
    if not (base / "ok").exists():
        p = subprocess.run(
            [
                WORK / "tilt",
                "still",
                pm.work / "scenes/perfume_glass.nb",
                "1280",
                "720",
                str(spp),
                "1",
                base,
            ],
            check=False,
            env={
                **cpu.ENV,
                "SEED": str(seed),
                "NB_ADAPTIVE": "0.02",
                "NB_CORE_GUIDE_HDR": "1",
                "NB_RENDER_CORE": "1",
                "TILT": ",".join(map(str, variant)),
                "PREFIX": str(base),
                "REGION": ",".join(map(str, box)),
            },
            capture_output=True,
            text=True,
        )
        if p.returncode:
            raise RuntimeError(p.stderr[-900:])
        assert json.loads(p.stdout.splitlines()[-1])["device"] == "cpu"
        (base / "ok").write_text(str(variant))
    assert (base / "ok").read_text() == str(variant)
    return base


def main(root):
    d = root / "round147"
    truth = refs(root)
    results = []
    for mode, cfg in VARIANTS.items():
        for name, box in RECT.items():
            for s in SEEDS:
                p = run(name, box, s, mode, cfg, 96)
                for n in [16, 32, 48, 64, 96]:
                    a = (
                        np.fromfile(p / str(n), "<f4")
                        .reshape(box[3], box[2], 9)[:, :, :3]
                        .astype(float)
                    )
                    if name == "base":
                        bias, err = stat(a, truth.mean(0))
                        em = max(abs(stat(a, t)[0]) for t in truth)
                        block = stat(blocks(a), blocks(truth.mean(0)))[1]
                    else:
                        t = np.memmap(
                            root / f"round128/cycles/perfume_glass_{s}.f32",
                            mode="r",
                            dtype="<f4",
                            shape=(720, 1280, 3),
                        )[565:, 740:780].astype(float)
                        bias, err = stat(a, t)
                        em = abs(bias)
                        block = stat(a.mean(0), t.mean(0))[1]
                    results.append(
                        {
                            "variant": mode,
                            "region": name,
                            "seed": s,
                            "spp": n,
                            "bias": bias,
                            "error": err,
                            "max_mean": em,
                            "block_error": block,
                        }
                    )
            test = [
                r
                for r in results
                if r["region"] == name
                and r["variant"] == mode
                and r["spp"] == (64 if name == "base" else 32)
            ]
            print(
                mode,
                name,
                np.round(
                    [[r["bias"], r["error"], r["block_error"]] for r in test], 2
                ).tolist(),
                flush=True,
            )
            save(d / "proposals.csv", results)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    main(Path(sys.argv[2]))

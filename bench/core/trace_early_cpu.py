"""Independent two-thread CPU sanity checks of the opt-in Metal sample schedules."""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as film
from paired_pacing import save
from product_linear import image
from trace_breakdown import SAFE
from trace_schedule import swap


def instrument(src):
    assert src == film.BUILD / "crates/neoblender-render/src"
    ex = src.parent / "examples"
    name = ex / "cpu_low.rs"
    name.write_text((ex / "gpu_bench.rs").read_text())
    swap(
        name,
        "neoblender_render::prepare_persistent();",
        "assert!(device==neoblender_render::RenderDevice::Cpu && !denoise);",
    )
    p = src / "adaptive.rs"
    swap(p, "((self.min_samples + 1) | (self.step - 1)) + 1", "self.min_samples")
    swap(
        p,
        "let next = if done < first {",
        "let next = if done==4 {8} else if done < first {",
    )
    swap(
        p,
        "done >= self.first_check() && done % self.step == 0",
        "done >= self.first_check() && (matches!(done,4|8) || done % self.step==0)",
    )
    p = src / "pathtracer.rs"
    s = p.read_text()
    i = s.index("    (color, albedo, normal)", s.index("fn render_cpu_adaptive("))
    p.write_text(
        s[:i]
        + """    let paths=px.iter().map(|p|u64::from(p.count)).sum::<u64>();
    eprintln!("paths86 {paths}");
"""
        + s[i:]
    )
    p = src / "oidn.rs"
    swap(
        p,
        "let arms = if local { &candidates[..] } else { &controls[..] };",
        """assert!(local);
    let arms = [candidates[0],candidates[2],controls[1]];
    let arms=&arms[..];""",
    )
    swap(p, "for warm in [true, false] {", "for warm in [false] {")
    swap(
        p,
        """let band = still_band::Band::detect(w, h, 16, c, a, n)
                    .expect("no eligible band, do not substitute a different filter");""",
        """let step=std::env::var("TRIAL_STEP").unwrap().parse::<usize>().unwrap();
                let Some(band) = still_band::Band::detect(w,h,step,c,a,n) else {println!("no_band");return;};""",
    )
    swap(
        p,
        """joint_guides::smooth(pw, &mut aa, &mut nn, if label == "local" { 16. } else { 4. });""",
        """still_band::joint(pw,&mut aa,&mut nn,16.);""",
    )


def neighbor(src, strict=False):
    # This probe is confined to the CPU-only snapshot. Neighbours vote
    # about a pixel without using that pixel's own Monte Carlo radiance.
    instrument(src)
    p = src / "pathtracer.rs"
    swap(
        p,
        "let stop = a.next_stop(done, spp);",
        """let trial=std::env::var("NB_ADAPTIVE_MIN").unwrap().parse::<u32>().unwrap();
        let stop=if done==0 {trial} else {a.next_stop(done, spp)};""",
    )
    swap(
        p,
        "done = stop;\n        if done < spp && a.is_check(done) {",
        """done=stop;
        if done==trial {
            let s=done as f32;
            let match3=|v:[f32;3],u:[f32;3],eps:f32,rel:f32| {
                (0..3).all(|k| (v[k]-u[k]).abs()<=s*eps+rel*v[k].abs().max(u[k].abs()))
            };
            active.par_iter_mut().enumerate().for_each(|(i,b)| {
                let (x,y)=(i%wu,i/wu);
                if x<3 || x+3>=wu || y<3 || y+3>=hu {return;}
                let p=px[i-1];
                for r in [1,3] {
                    for dy in [-r,0,r] {
                        for dx in [-r,0,r] {
                            if dx==0 && dy==0 {continue;}
                            let j=i.wrapping_add_signed(dy*wu as isize+dx);
                            let q=px[j];
                            if !match3(p.n,q.n,0.045,0.) || !match3(p.a,q.a,0.02,0.03)
                                || !match3(p.c,q.c,0.008,0.08) {return;}
                        }
                    }
                }
                *b=false;
            });
            eprintln!("neighbor left {}",active.iter().filter(|b|**b).count());
            continue;
        }
        if done < spp && a.is_check(done) {""",
    )

    if strict:
        swap(p, "match3(p.c,q.c,0.008,0.08)", "match3(p.c,q.c,0.001,0.05)")


def run(root, version=86):
    assert version in (86, 88, 89, 91, 92)
    d = root / f"round{version}"
    d.mkdir(parents=True, exist_ok=True)
    film.BUILD = pm.work / f"cpu-early{version}"
    film.SRC = pm.work / f"source-v{min(version, 88)}"
    if not film.BUILD.exists():
        shutil.copytree(film.SRC, film.BUILD)
    filt = film.prepare(
        instrument=(lambda src: neighbor(src, version == 92))
        if version in (91, 92)
        else instrument
    )
    tracer = film.build("cpu_low")
    rows = []
    for seed in pm.seeds[:2]:
        for sc, experiments in zip(
            SAFE,
            [
                [(4, 4), (4, 8), (4, 16), (4, 32), (8, 32)],
                [(4, 8), (4, 16), (4, 32), (4, 64), (8, 64), (8, 128)],
            ],
            strict=True,
        ):
            ref = image(root / f"round70/cycles/{sc}_{seed}.f32", 1280, 720).astype(
                float
            )
            if version == 88:
                experiments = (
                    [(4, 64), (4, 96), (4, 128), (8, 96)]
                    if sc == SAFE[0]
                    else [(4, 96), (4, 128), (8, 96)]
                )
            grid = [(n, s, "0.05") for n, s in experiments]
            if version == 89:
                # The aperture, Cycles reference, beauty net, and all ray
                # depths are fixed. Vary only the Neo allocation policy.
                grid = (
                    [
                        (4, 56, "0.05"),
                        (4, 64, "0.07"),
                        (4, 80, "0.09"),
                        (4, 96, "0.12"),
                        (4, 112, "0.16"),
                    ]
                    if sc == SAFE[0]
                    else [
                        (4, 80, "0.035"),
                        (4, 96, "0.035"),
                        (4, 96, "0.02"),
                        (8, 80, "0.05"),
                        (8, 96, "0.075"),
                        (8, 112, "0.1"),
                    ]
                )
            if version in (91, 92):
                grid = (
                    [(1, 80, "0.09"), (2, 80, "0.09"), (1, 96, "0.09"), (2, 96, "0.09")]
                    if sc == SAFE[0]
                    else []
                )
            for first, spp, threshold in grid:
                with tempfile.TemporaryDirectory(dir=pm.work) as tmp:
                    td = Path(tmp)
                    env = {
                        **film.ENV,
                        "NB_RENDER_CORE": "1",
                        "NB_PHYSICS_REFERENCE": str(int(version == 86)),
                        "NB_CORE_GUIDE_HDR": "1",
                        "NB_ADAPTIVE": threshold,
                        "NB_ADAPTIVE_MIN": str(first),
                        "NB_DUMP_AOV": str(td / "raw"),
                        "SEED": str(seed),
                    }
                    p = subprocess.run(
                        [
                            tracer,
                            "still",
                            pm.work / f"scenes/{sc}.nb",
                            "1280",
                            "720",
                            str(spp),
                            "1",
                            tmp,
                        ],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=True,
                        timeout=240,
                    )
                    r = json.loads(p.stdout.splitlines()[-1])
                    assert r["device"] == "cpu" and r["denoiser"] == "none"
                    avg = (
                        float(re.search(r"paths86 (\d+)", p.stderr)[1]) / 921600
                        if first < spp
                        else spp
                    )
                    for step in [32] if version in (89, 91, 92) else [16, 32]:
                        proc = subprocess.run(
                            [filt, tmp, tmp, "true", str(sc == SAFE[1]).lower()],
                            env={**film.ENV, "TRIAL_STEP": str(step)},
                            capture_output=True,
                            text=True,
                            check=True,
                        )
                        if "no_band" in proc.stdout:
                            print("no band", sc, seed, spp, step, flush=True)
                            continue
                        for line in proc.stdout.splitlines():
                            mode, width, _, _ = line.split(",")
                            x = image(td / f"{mode}.f32", 1280, 720).astype(float)
                            rows.append(
                                {
                                    "scene": sc,
                                    "seed": seed,
                                    "spp": spp,
                                    "first": first,
                                    "threshold": threshold,
                                    "avg": avg,
                                    "step": step,
                                    "width": int(width),
                                    "policy": mode,
                                    "energy": 100 * (x.mean() / ref.mean() - 1),
                                    "error": 100
                                    * np.sqrt(
                                        np.mean((x - ref) ** 2) / np.mean(ref**2)
                                    ),
                                }
                            )
                        print(
                            sc,
                            seed,
                            first,
                            spp,
                            threshold,
                            round(avg, 2),
                            step,
                            width,
                            *[round(e["error"], 3) for e in rows[-3:]],
                            flush=True,
                        )
                        save(d / "cpu.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), int(sys.argv[2]) if len(sys.argv) > 2 else 86)

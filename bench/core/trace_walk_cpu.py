"""CPU-only prefix pilot for the R7 dielectric scheduler. No active or adaptive stop in the tape."""

import json
import shutil
import subprocess
import sys

import numpy as np
import product_metal as pm
import trace_cpu_film as film
from trace_refill import SEEDS
from trace_schedule import swap

WORK = pm.work / "transport-r7-early"
X, W, H = 464, 352, 720
STOPS = (4, 8, 16, 32, 48, 64, 80, 96)


def build(remap=False):
    shutil.copytree(pm.work / "source-v123", WORK)
    src = WORK / "crates/neoblender-render"
    p = src / "src/pathtracer.rs"
    swap(
        p,
        "let stop = a.next_stop(done, spp);",
        "let stop = match done { 0=>4,4=>8,_=>a.next_stop(done,spp) };",
    )
    swap(
        p,
        "struct GlassSplitSample {",
        "struct GlassSplitSample {\n    primary_glass: bool,",
    )
    swap(
        p,
        "\n        path_len += h.t;",
        "\n        if camera_ray { split.primary_glass=mi.m.transmission>1e-5; }\n        path_len+=h.t;",
    )
    swap(
        p,
        "        half: [f32; 3],\n        a: [f32; 3],",
        "        half: [f32; 3],\n        glass: f32,\n        square: f32,\n        a: [f32; 3],",
    )
    swap(
        p,
        "let r = trace_path::<false>(ctx, o, d, &mut s, &mut GlassSplitSample::default(), hdr);",
        """let mut info=GlassSplitSample::default();
                        let r=trace_path::<false>(ctx,o,d,&mut s,&mut info,hdr);
                        assert!(hdr);
                        if info.primary_glass { p.glass+=1.; }
                        let l=0.2126*r.l[0]+0.7152*r.l[1]+0.0722*r.l[2];
                        p.square+=l*l;""",
    )
    swap(
        p,
        "done = stop;\n        if done < spp && a.is_check(done) {",
        """done=stop;
        {
            use std::io::Write;
            let root=std::path::PathBuf::from(std::env::var_os("TAPE").unwrap());
            let mut f=std::io::BufWriter::new(std::fs::File::create(root.join(format!("prefix{stop}"))).unwrap());
            for p in &px {
                assert_eq!(p.count,stop);
                for v in [p.glass,p.square].into_iter().chain([p.c,p.half,p.a,p.n].into_iter().flatten()) {
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            }
            f.flush().unwrap();
        }
        if false && done<spp && a.is_check(done) {""",
    )
    ex = src / "examples/cpu_low.rs"
    shutil.copyfile(src / "examples/gpu_bench.rs", ex)
    swap(
        ex,
        "neoblender_render::prepare_persistent();",
        "assert!(device==neoblender_render::RenderDevice::Cpu && !denoise);",
    )
    swap(
        ex,
        "                    samples: spp,",
        f"                    samples: spp,\n                    window:Some(neoblender_render::PixelRect{{x:{X},y:0,w:{W},h:{H}}}),",
    )
    if remap:
        # Only a diagnostic CPU copy. Use the same RR and maintain a fresh
        # Sobol coordinate after a non-specular edge or a tiny CDF interval.
        swap(
            p,
            "let mut bounce: u32 = 0;",
            """let mut bounce: u32 = 0;
        let mut split_u = 0.0f32;
        let mut interval = 0.0f32;""",
        )
        swap(
            p,
            "        let u_bsdf = s.next4();",
            """        let mut u_bsdf = s.next4();
        let boundary=cl.n==1 && cl.lobes[0].kind==LobeKind::Glass &&
                cl.lobes[0].alpha==0.0 && cl.lobes[0].eta!=1.0;
        if boundary {
            if interval < 1.0/512.0 { interval=1.;split_u=u_bsdf[3]; }
            u_bsdf[3]=split_u;
        } else {interval=0.;}""",
        )
        swap(
            p,
            "        if SPLIT {\n            split.branch = split.branch.at_hit(\n                camera_ray,\n                mi.m.transmission > WEIGHT_CUTOFF,\n                matches!(label,",
            """        if boundary {
            let layer=&cl.lobes[0];
            let (fr,_)=fresnel_dielectric(dot(wi,layer.n).clamp(0.,1.),layer.eta);
            let pr=fr/(fr+avg(scale(layer.tint_t,1.-fr))).max(1e-12);
            let reflected=matches!(label,Label::Mirror);
            let chance=if reflected {pr} else {1.-pr};
            split_u=((split_u-if reflected {0.} else {pr})/chance).clamp(0.,0.99999994);
            interval*=chance;
        }
        if SPLIT {
            split.branch = split.branch.at_hit(
                camera_ray,
                mi.m.transmission > WEIGHT_CUTOFF,
                matches!(label,""",
        )
    film.BUILD = WORK
    shutil.copy2(film.build("cpu_low"), WORK / "tape")


def read(s, k):
    return np.memmap(WORK / f"s{s}/prefix{k}", mode="r", dtype="<f4", shape=(H, W, 14))


def run():
    for s in SEEDS:
        d = WORK / f"s{s}"
        d.mkdir()
        opts = {
            **film.ENV,
            "NB_RENDER_CORE": "1",
            "NB_CORE_GUIDE_HDR": "1",
            "NB_ADAPTIVE": "0.03",
            "NB_ADAPTIVE_MIN": "4",
            "SEED": str(s),
            "TAPE": str(d),
            "RAYON_NUM_THREADS": "3",
        }
        rec = subprocess.run(
            [
                WORK / "tape",
                "still",
                pm.work / "scenes/perfume_glass.nb",
                "1280",
                "720",
                "96",
                "1",
                d,
            ],
            check=False,
            env=opts,
            capture_output=True,
            text=True,
        )
        (d / "cpu.log").write_text(rec.stdout + rec.stderr)
        rec.check_returncode()
        meta = json.loads(rec.stdout.splitlines()[-1])
        assert meta["device"] == "cpu" and meta["denoiser"] == "none"
        for k in STOPS:
            assert read(s, k).nbytes == (d / f"prefix{k}").stat().st_size
        print(s, "pure glass", int((read(s, 8)[:, :, 0] == 8).sum()), flush=True)


if __name__ == "__main__":
    if "cdf" in sys.argv:
        WORK = WORK.with_name("transport-r7-cdf")
    if "build" in sys.argv:
        build("cdf" in sys.argv)
    if "run" in sys.argv:
        run()

"""Count path events on common frozen CPU prefixes. No use of Metal or wall-time extrapolation."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as cpu
from paired_pacing import save
from trace_schedule import swap
from trace_walk_cpu import SEEDS, H, W, X, read
from trace_walk_screen import guarded

BUILD = pm.work / "hop-r7-occupied"
POLICIES = ["old", "floor32-32", "floor32-48"]
FIELDS = [
    "query",
    "hit",
    "contact_in",
    "shade",
    "smooth_glass",
    "other_glass",
    "closure_nee",
    "shadow",
    "emitter_tests",
    "emitter_hit",
    "emitter_hit_delta",
    "heavy_path",
    "rect_excluded",
    "excluded_hits",
]
N = len(FIELDS)


def build():
    shutil.copytree(pm.work / "source-v141", BUILD)
    lib = BUILD / "crates/neoblender-render"
    p = lib / "src/pathtracer.rs"
    swap(
        p,
        "struct GlassSplitSample {",
        f"struct GlassSplitSample {{\n    work: [u32;{N}],",
    )
    module = Path("crates/neoblender-render/src/clear_sphere.rs").resolve()
    src = p.read_text() + f'\n#[path="{module}"] mod clear_sphere;\n'
    tag = src.index("fn trace_path<const SPLIT")
    early = src[:tag]
    main = src[tag:]

    def before(a, b):
        nonlocal main
        assert a in main
        main = main.replace(a, b + "\n" + a, 1)

    before(
        "        let hit = ctx.beauty_hit(o, d, skip, contact_source.take());",
        """        split.work[0]+=1;
        if contact_source.is_some() {split.work[2]+=1;}""",
    )
    before(
        "        let t_geo = hit.as_ref()",
        "        if hit.is_some() {split.work[1]+=1;}",
    )
    before(
        "        if !camera_ray {",
        """
        // One immutable scene per process in this offline executable.
        static TEST:std::sync::OnceLock<clear_sphere::Ball>=std::sync::OnceLock::new();
        let ball=TEST.get_or_init(|| {
            let bb=ctx.cpu_tris().iter().filter(|tri|ctx.mats[tri.mat_idx as usize].m.transmission>WEIGHT_CUTOFF).map(|tri|tri.aabb());
            let planes=ctx.lights.analytic.iter().filter_map(|l|match &l.shape {
                LightShape::Rect {c,n,..} if l.glossy=>Some((*c,*n)),
                _=>None,
            });
            let ball=clear_sphere::Ball::build(bb,planes);
            assert!(ball.radius2>0.);
            eprintln!("interior {:?} radius {}",ball.center,ball.radius2.sqrt());
            ball
        });
        let excludes=ball.excludes(o,d,t_geo);
""",
    )
    before(
        "                    if let Some(t) = rect_intersect",
        "                    split.work[8]+=1; if excludes {split.work[12]+=1;}",
    )
    before(
        "                            let hit = RectQuery::Hit",
        "                            split.work[9]+=1; if excludes {split.work[13]+=1;} if mis_pdf<=0. {split.work[10]+=1;}",
    )
    before(
        "        let cl = build_closure_for_ray(",
        """        split.work[3]+=1;
        if mi.m.transmission>WEIGHT_CUTOFF {
            if surf.rough==0. && mi.m.transmission==1. {split.work[4]+=1;} else {split.work[5]+=1;}
        }""",
    )
    before(
        "        // Next-event estimation\n        if let Some(ls) = sample_light",
        "        split.work[6]+=1;",
    )
    before(
        "                        let vis = shadow(\n                            ctx.bvh4()",
        "                        split.work[7]+=1;",
    )
    p.write_text(early + main)
    swap(
        p,
        "        half: [f32; 3],\n        a: [f32; 3],",
        f"""        work: [[u32;{N}];3],
        prefix: [f32;3],
        half: [f32; 3],
        a: [f32; 3],""",
    )
    swap(
        p,
        "    while done < spp {\n        let stop = a.next_stop(done, spp);",
        """    let base=std::path::PathBuf::from(std::env::var_os("TAPE").unwrap());
    let budgets=std::fs::read(base.join("caps.u8")).unwrap();
    assert_eq!(budgets.len(),3*wu*hu);
    while done < spp {
        let stop = spp;""",
    )
    swap(
        p,
        "                    for si in done..stop {\n                        let (mut s, o, d) = cam.ray(x0 + x, y0 + py, seed, si);",
        """                    let i=3*(py*wu+x);
                    let caps=&budgets[i..i+3];
                    for si in done..u32::from(*caps.iter().max().unwrap()) {
                        let (mut s, o, d) = cam.ray(x0 + x, y0 + py, seed, si);""",
    )
    swap(
        p,
        "let r = trace_path::<false>(ctx, o, d, &mut s, &mut GlassSplitSample::default(), hdr);",
        """let mut record=GlassSplitSample::default();
                        let r=trace_path::<false>(ctx,o,d,&mut s,&mut record,hdr);
                        if si<8 {p.prefix=add(p.prefix,r.l);}
                        record.work[11]=u32::from(record.work[0]>=8);
                        for (idx,&cap) in caps.iter().enumerate() {
                           if si<u32::from(cap) {
                              for (sum,n) in p.work[idx].iter_mut().zip(record.work) {*sum+=n;}
                           }
                        }""",
    )
    swap(
        p,
        "done = stop;\n        if done < spp && a.is_check(done) {",
        """done=stop;
        {
            use std::io::Write;
            let mut dest=std::io::BufWriter::new(std::fs::File::create(base.join("counters.bin")).unwrap());
            for p in &px {
                for v in p.prefix {dest.write_all(&v.to_le_bytes()).unwrap();}
                for &v in p.work.iter().flatten() {dest.write_all(&v.to_le_bytes()).unwrap();}
            }
            dest.flush().unwrap();
        }
        if done < spp && a.is_check(done) {""",
    )
    ex = lib / "examples/hop_probe.rs"
    shutil.copyfile(ex.with_name("gpu_bench.rs"), ex)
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
    cpu.BUILD = BUILD
    shutil.copy2(cpu.build("hop_probe"), BUILD / "probe")


def measure(root):
    d = root / "round128"
    events = []
    for seed in SEEDS:
        f = BUILD / f"s{seed}"
        f.mkdir(exist_ok=True)
        data = dict(guarded(seed))
        caps = np.stack([data[x] for x in POLICIES], -1)
        assert caps.min() >= 8 and caps.max() <= 96
        caps.astype("u1").tofile(f / "caps.u8")
        env = {
            **cpu.ENV,
            "NB_RENDER_CORE": "1",
            "NB_CORE_GUIDE_HDR": "1",
            "NB_ADAPTIVE": "0.03",
            "NB_ADAPTIVE_MIN": "4",
            "SEED": str(seed),
            "TAPE": str(f),
            "RAYON_NUM_THREADS": "2",
        }
        proc = subprocess.run(
            [
                BUILD / "probe",
                "still",
                pm.work / "scenes/perfume_glass.nb",
                "1280",
                "720",
                "96",
                "1",
                f,
            ],
            env=env,
            capture_output=True,
            check=True,
        )
        print(proc.stderr.decode().strip()[-120:])
        result = json.loads(proc.stdout.splitlines()[-1])
        assert result["device"] == "cpu" and result["denoiser"] == "none"
        buf = np.fromfile(f / "counters.bin", "<u4").reshape(H, W, 3 + 3 * N)
        check = buf[:, :, :3].view("<f4")
        expected = read(seed, 8)[:, :, 2:5]
        peak = np.max(abs(check - expected))
        print("prefix", seed, peak, flush=True)
        assert peak < 1.0e-5
        counters = buf[:, :, 3:].reshape(H, W, 3, N)
        mask = read(seed, 8)[:, :, 0]
        for j, label in enumerate(POLICIES):
            for zone, keep in [
                ("all", mask >= 0),
                ("glass", mask == 8),
                ("edge", (mask > 0) & (mask < 8)),
                ("other", mask == 0),
            ]:
                row = {
                    "seed": seed,
                    "policy": label,
                    "area": zone,
                    "pixels": int(keep.sum()),
                    "paths": int(caps[:, :, j][keep].sum()),
                    "prefix_peak": peak,
                    **dict(
                        zip(
                            FIELDS,
                            counters[:, :, j][keep].sum(0).astype(int),
                            strict=True,
                        )
                    ),
                }
                assert (
                    row["query"] >= row["hit"] == row["shade"]
                    and row["emitter_tests"]
                    >= row["emitter_hit"]
                    >= row["emitter_hit_delta"]
                )
                assert row["excluded_hits"] == 0
                events.append(row)
        save(d / "events.csv", events)
    costs = []
    for key in POLICIES:
        e = [x for x in events if x["policy"] == key and x["area"] == "all"]
        a = {k: sum(x[k] for x in e) for k in ["paths", *FIELDS]}
        costs.append(
            {
                "policy": key,
                **a,
                "queries_per_path": a["query"] / a["paths"],
                "smooth_pct": 100 * a["smooth_glass"] / a["shade"],
                "long_pct": 100 * a["heavy_path"] / a["paths"],
            }
        )
    save(d / "hops.csv", costs)


if __name__ == "__main__":
    if "build" in sys.argv:
        build()
    if "run" in sys.argv:
        measure(Path(sys.argv[1]).resolve())

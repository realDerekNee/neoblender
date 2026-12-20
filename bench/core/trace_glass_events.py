"""CPU-only labeled emitter events. Diagnostics do not alter path sampling."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import product_metal as pm
import trace_cpu_film as cpu
from paired_pacing import save
from trace_schedule import swap

WORK = pm.work / "glass-events-r8"
BOX = {
    "base": (619, 393, 59, 69),
    "rim": (756, 584, 12, 134),
    "reflect": (702, 576, 50, 144),
}


def build():
    shutil.copytree(pm.work / "source-v143", WORK)
    lib = WORK / "crates/neoblender-render"
    p = lib / "src/pathtracer.rs"
    swap(
        p,
        "struct GlassSplitSample {",
        "struct GlassSplitSample {\n    route:u64, emitter:u64,",
    )
    swap(
        p,
        "                    let mut c_lt = scale(mul(tp, le), w);",
        """                    split.emitter=(li as u64+1)<<56 | split.route;
                    let mut c_lt = scale(mul(tp, le), w);""",
    )
    swap(
        p,
        "        if SPLIT {\n            split.branch = split.branch.at_hit(\n                camera_ray,\n                mi.m.transmission > WEIGHT_CUTOFF,\n                matches!(label,",
        """        split.route=(split.route<<4)|match label {
             Label::Refract | Label::StraightThrough=> if backfacing {2}else{1},
             Label::Mirror=> if mi.m.transmission>WEIGHT_CUTOFF {if backfacing {4} else {3}} else {5},
             Label::Diffuse=>6,Label::Glossy=>7, Label::Transmit=>8,
        };
        if SPLIT {
            split.branch = split.branch.at_hit(
                camera_ray,
                mi.m.transmission > WEIGHT_CUTOFF,
                matches!(label,""",
    )
    swap(
        p,
        "    let mut done = 0u32;\n    while done < spp {",
        """    let mut done = 0u32;
    let totals=std::sync::Mutex::new(std::collections::BTreeMap::<u64,(usize, f64, f64)>::new());
    while done < spp {""",
    )
    swap(
        p,
        "let r = trace_path::<false>(ctx, o, d, &mut s, &mut GlassSplitSample::default(), hdr);",
        """let mut split=GlassSplitSample::default();
                        let r=trace_path::<false>(ctx,o,d,&mut s,&mut split,hdr);
                        let l=avg(r.l) as f64;
                        if l>0. {
                            let mut t=totals.lock().unwrap();
                            let v=t.entry(split.emitter).or_default();
                            v.0+=1; v.1+=l;v.2+=l*l;
                        }""",
    )
    swap(
        p,
        "done = stop;\n        if done < spp && a.is_check(done) {",
        """done = stop;
        if done==spp {eprintln!("EVENTS {}",serde_json::to_string(&*totals.lock().unwrap()).unwrap());}
        if false && done < spp && a.is_check(done) {""",
    )
    ex = lib / "examples/events147.rs"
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
    shutil.copy2(cpu.build("events147"), WORK / "events")


def run(dest):
    data = []
    for name, box in BOX.items():
        base = WORK / name
        base.mkdir(exist_ok=True)
        spp = 512
        output = subprocess.run(
            [
                WORK / "events",
                "still",
                pm.work / "scenes/perfume_glass.nb",
                "1280",
                "720",
                str(spp),
                "1",
                base,
            ],
            capture_output=True,
            text=True,
            env={
                **cpu.ENV,
                "REGION": ",".join(map(str, box)),
                "NB_ADAPTIVE": "0.01",
                "NB_CORE_GUIDE_HDR": "1",
                "NB_RENDER_CORE": "1",
                "SEED": "7937",
            },
            check=True,
        )
        assert json.loads(output.stdout.splitlines()[-1])["device"] == "cpu"
        (tot,) = [
            json.loads(x[7:])
            for x in output.stderr.splitlines()
            if x.startswith("EVENTS ")
        ]
        energy = sum(x[1] for x in tot.values())
        var = sum(x[2] for x in tot.values())
        for key, (n, value, v) in sorted(tot.items(), key=lambda a: -a[1][1]):
            k = int(key)
            path = "".join("0TtRrMDGS"[int(x)] for x in f"{k & ((1 << 56) - 1):x}")
            data.append(
                {
                    "zone": name,
                    "paths": box[2] * box[3] * spp,
                    "lamp": k >> 56,
                    "route": path,
                    "count": n,
                    "contribution": value,
                    "energy_pct": 100 * value / energy,
                    "second_pct": 100 * v / var,
                }
            )
            if value > 0.025 * energy:
                print(
                    name,
                    k >> 56,
                    path,
                    n,
                    round(value / n, 4),
                    round(value / energy, 4),
                    round(v / var, 4),
                    flush=True,
                )
        save(dest / "events.csv", data)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    run(Path(sys.argv[2]))

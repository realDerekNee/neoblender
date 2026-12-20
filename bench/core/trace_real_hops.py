"""CPU-only per-ray A/B on fixed R11 snapshots. Timings of this instrumented path are not prices."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import product_metal as pm
import trace_cpu_film as cpu
from paired_pacing import save
from trace_room_axes import encode

REV = "0676c9fb2db9"
CPU_REV = "be0c8411337b"
BRIDGE = "170b2ebe"
BUILD = pm.work / "core-r8-verified"
SCENES = {"monster": (240, 240, 1659166), "classroom": (320, 180, 1252122)}
SEEDS = [42, 1877, 37447]
SPP = 8
FIELDS = [
    "queries",
    "hits",
    "alpha",
    "skipped_depth",
    "skipped_rr",
    "materials",
    "map_reads",
    "normal_maps",
    "closures",
    "source_sss",
    "closures_sss",
    "nee",
    "shadow",
    "sampled_bsdf",
    "rejected_sample",
    "zero_throughput",
    "mirror_option",
    "reject_fold",
    "reject_geo",
    "reject_eval",
    "reject_facet",
    "reject_other",
    "reject_plain_valid",
    "height_fetches",
]


def show(rev, name):
    return subprocess.check_output(["git", "show", rev + ":" + name], text=True)


def traced(source):
    anchor = "fn trace_path<const SPLIT: bool>("
    a = source.index(anchor)
    b = source.index("pub fn render_pathtrace(", a)
    before, body, after = source[:a], source[a:b], source[b:]
    # Record the exact rejection branch without consuming a random draw.
    for condition, reason in [
        ("(label == Label::Transmit) != gtrans", 18),
        ("!(pdf > 0.0) || is_zero(f)", 19),
        ("wil[2] <= 0.0", 20),
        ("chi <= 0.0", 20),
    ]:
        needle = "if " + condition + " {"
        start = before.index("fn sample_closure(")
        pos = before.index(needle, start) + len(needle)
        before = before[:pos] + f" WHY.set({reason});" + before[pos:]
    draw = "mirror_proposal(ls, p, l.n, u, wo)?"
    assert before.count(draw) == 1
    before = before.replace(
        draw, "mirror_proposal(ls, p, l.n, u, wo).or_else(|| { WHY.set(17); None })?"
    )
    # Keep every uninstrumented call in the crate on the original path.
    before = before.replace("trace_path::<false>", "trace_path::<false,false>")
    after = after.replace("trace_path::<false>", "trace_path::<false,false>")
    body = body.replace(anchor, "fn trace_path<const SPLIT: bool, const PRUNE: bool>(")
    counters = r"""
thread_local! { static WHY: std::cell::Cell<usize> = const { std::cell::Cell::new(21) }; }
type Count141 = std::sync::atomic::AtomicU64;
static VISITS: [Count141; 2*64*NFIELDS] = [const { Count141::new(0) }; 2*64*NFIELDS];
static SOURCE_SSS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
pub fn init_probe(keys: Vec<String>) { SOURCE_SSS.set(keys).unwrap(); }
pub fn save_probe() {
    let rows:Vec<_>=VISITS.iter().map(|c|c.load(std::sync::atomic::Ordering::Relaxed)).collect();
    println!("VISITS {}",serde_json::to_string(&rows).unwrap());
}
""".replace("NFIELDS", str(len(FIELDS)))
    # Insert outside any function attributes.
    after += counters + Path(__file__).with_name("real_height.rs").read_text()

    def replace(needle, value):
        nonlocal body
        assert body.count(needle) == 1, needle
        body = body.replace(needle, value)

    def insert(needle, value):
        replace(needle, value + "\n" + needle)

    replace(
        "    loop {\n        let hit = ctx.beauty_hit",
        r"""    let mut ordinal = 0;
    loop {
        assert!(ordinal<64);
        let start = (usize::from(PRUNE)*64 + ordinal)*NFIELDS;
        let inc = |idx: usize,k: u64| {VISITS[start+idx].fetch_add(k,std::sync::atomic::Ordering::Relaxed);};
        ordinal+=1;
        inc(0,1);
        let hit = ctx.beauty_hit""".replace("NFIELDS", str(len(FIELDS))),
    )
    insert("        let t_geo = hit.as_ref()", "        inc(1,hit.is_some() as u64);")
    insert("            if ua < pass {", "            inc(2, (ua<pass) as u64);")
    # Exactly one termination test after any stochastic alpha pass. At
    # unlit, thin, emissive or guide-generating hits keep the original order.
    replace(
        "let surf = mi.surface(tri, h.u, h.v, base, rough, n);",
        """let pre_height=n;
        let mut surf = mi.surface(tri, h.u, h.v, base, rough, n);""",
    )
    insert(
        "        if mi.m.thickness == Some(0.0)",
        """        if let Some(&params)=HEIGHTS.get().unwrap().get(&mi.m.name) {
            let source_n = if backfacing {neg(pre_height)} else {pre_height};
            let (surface,reads)=probe_height(tri,[h.u,h.v],mi,ng,source_n,path_len*ctx.pixel_spread,&mut surf.base,params);
            n=surface;
            inc(23,reads);
        }""",
    )
    p = body.index("        if terminate_next {")
    q = body.index("        if cl.n == 0 {", p)
    old = body[p:q]
    assert old.count("s.next1()") == 1 and old.count("break;") == 3
    guarded = (
        old.replace("break;", "inc(3,1); break;", 1)
        .replace("                    break;", "                    inc(4,1); break;")
        .replace("                break;", "                inc(4,1); break;")
    )
    assert guarded.count("inc(4,1)") == 2
    replace(old, "        if !early {\n" + guarded + "        }\n")
    insert(
        "        // Textures in object space",
        r"""        let early = PRUNE && !camera_ray && !aov_open && mi.m.thickness != Some(0.)
            && is_zero(mi.emission) && !mi.maps.as_ref().is_some_and(|m| m.unlit || m.emission.is_some());
        let source_sss = SOURCE_SSS.get().unwrap().iter().any(|name| *name==mi.m.name);
        inc(9,source_sss as u64);
        if early {
"""
        + guarded
        + r"""        }
        inc(5,1);
        if let Some(m)=&mi.maps {
            let used = [m.base.is_some(),m.rough.is_some(),m.metallic.is_some(),m.normal.is_some(),m.emission.is_some(),m.ao.is_some()];
            inc(6,used.into_iter().filter(|x|*x).count() as u64);
            inc(7,m.normal.is_some() as u64);
        }
""",
    )
    insert(
        "        let cl = build_closure_for_ray(",
        "        inc(8,1); inc(10,source_sss as u64);",
    )
    insert("        let u_light = s.next4();\n        let u_bsdf", "        inc(11,1);")
    insert(
        "                        let vis = shadow(\n                            ctx.bvh4(),",
        "                        inc(12,1);",
    )
    insert(
        "        let Some((wo, f, pdf, label)) = sample_closure",
        "        inc(13,1); WHY.set(21);",
    )
    insert(
        "        let Some((wo, f, pdf, label)) = sample_closure",
        "        inc(16,(ctx.lights.mirror_plane[..3].iter().any(|x|*x!=0.)) as u64);",
    )
    needle = "sample_closure(&cl, wi, u_bsdf, Some((&ctx.lights, p))) else {"
    replace(
        needle,
        needle
        + """ inc(14,1); inc(WHY.get(),1);
            if sample_closure(&cl,wi,u_bsdf,None).is_some(){inc(22,1);}""",
    )
    needle = "if maxc(tp) <= 0.0 || !tp[0].is_finite() {"
    replace(needle, needle + " inc(15,1);")
    call = "let r = trace_path::<SPLIT>(ctx, o, d, &mut s, &mut path_split, hdr);"
    assert after.count(call) == 1
    after = after.replace(
        call,
        r"""let r = trace_path::<SPLIT,false>(ctx, o, d, &mut s, &mut path_split, hdr);
                    let (mut same,o,d)=cam.ray(x0+px,y0+py,seed,si);
                    let candidate=trace_path::<SPLIT,true>(ctx,o,d,&mut same,&mut GlassSplitSample::default(),hdr);
                    for (a,b) in [(r.l,candidate.l),(r.albedo,candidate.albedo),(r.normal,candidate.normal)] {
                        assert!(a.into_iter().all(f32::is_finite));
                        assert_eq!(a.map(f32::to_bits),b.map(f32::to_bits),"pixel {px},{py}, sample {si}");
                    }""",
    )
    return before + body + after


def loader():
    text = show(BRIDGE, "crates/neoblender-render/examples/production.rs")
    code = text[text.index("use neoblender_ir") : text.index("#[cfg(not(")]
    a = code.index("    if let Some(volume)")
    b = code.index("    scene.environment.preset", a)
    code = code[:a] + code[b:]
    code = code.replace(
        "use serde_json::{json, Value};", "use serde_json::Value;"
    ).replace(", time::Instant", "")
    return (
        code
        + r"""
fn main() {
    let args:Vec<_>=std::env::args().collect();
    let folder=Path::new(&args[1]);
    let spec=read_json(Path::new(&args[2]));
    let mut scene=load(folder,&spec);
    let cycles:neoblender_ir::CyclesSettings=serde_json::from_value(spec["probe_cycles"].clone()).unwrap();
    scene.cycles=Some(cycles);
    neoblender_render::pathtracer::init_heights(serde_json::from_value(spec["probe_heights"].clone()).unwrap());
    neoblender_render::pathtracer::init_probe(spec["materials"].as_object().unwrap().iter()
        .filter(|(_,m)|m["subsurface_weight"].as_f64().unwrap_or(0.)>0.)
        .map(|(k,_)|k.clone()).collect());
    let opts=PathTraceOptions { width:args[3].parse().unwrap(),height:args[4].parse().unwrap(),
        samples:args[5].parse().unwrap(),seed:args[6].parse().unwrap(),device:RenderDevice::Cpu,
        denoise:false,max_bounces:cycles.max_bounces,exposure:spec["exposure"].as_f64().unwrap() as f32,
        ..Default::default() };
    let (_img,_stats)=neoblender_render::render_pathtrace_with_stats(&scene,&EvaluatedFrame::default(),&opts);
    neoblender_render::pathtracer::save_probe();
}
"""
    )


def build():
    src = pm.work / "source-v137"
    assert Path("target/rev137").read_text().strip() == REV
    p = Path("crates/neoblender-render/src/pathtracer.rs")
    for file in ["metal_pt.metal", "metal_pt.rs", "pathtracer/transport.rs"]:
        f = p.with_name(file) if "/" not in file else p.parent / file
        assert (src / f).read_text() == show(REV, str(f))
    # Only transplant these two CPU functions from the corrected revision.
    # The Studio timer and scene bridge remain byte-for-byte identical.
    text = (src / p).read_text()
    old = show(REV, str(p))
    new = show(CPU_REV, str(p))
    for fn in ["fn sample_closure(", "fn exit_layer("]:

        def function(t, fn=fn):
            start = t.index(fn)
            return t[start : t.index("\n}", start) + 2]

        assert text.count(function(old)) == 1
        text = text.replace(function(old), function(new))
    body = traced(text)
    reader = loader()
    if not BUILD.exists():
        shutil.copytree(src, BUILD)
    (BUILD / p).write_text(body)
    (BUILD / p.parent.parent / "examples/hops141.rs").write_text(reader)
    cpu.BUILD = BUILD
    return cpu.build("hops141")


def prepare(d, base, scene, flat=False, direct=False):
    w, h, tris = SCENES[scene]
    folder = base / scene / "int11"
    spec = json.loads((folder / "scene.json").read_text())
    assert spec["triangles"] == tris and (spec["frame"], spec["shift"]) == (
        1,
        [0.0, 0.0],
    )
    assert w * spec["height"] == h * spec["width"]
    saved = {}
    for path in sorted(folder.iterdir()):
        if path.name in ("scene.json", "geometry.bin", "world.hdr", "overlay.bin") or (
            path.name.startswith("map") and path.suffix == ".png"
        ):
            saved[path.name] = pm.digest(path)
    assert len([p for p in saved if p.startswith("map")]) == spec["tiles"]
    limits = spec["limits"]
    db, gb, tb = limits["bounces"]
    spec["probe_cycles"] = {
        "max_bounces": spec["bounces"],
        "diffuse_bounces": db,
        "glossy_bounces": gb,
        "transmission_bounces": tb,
        "transparent_max_bounces": limits["transparent_bounces"],
        "volume_bounces": limits["volume_bounces"],
        "sample_clamp_direct": limits["clamp"][0],
        "sample_clamp_indirect": limits["clamp"][1],
        "blur_glossy": limits["blur"],
        "use_light_tree": spec["use_light_tree"],
    }
    if scene == "classroom":
        encode(spec)
    # Sensitivity control only. A scalar height field must not be read
    # as an authored tangent normal by the CPU bridge.
    removed = []
    if flat:
        for k, m in spec["materials"].items():
            if "height_field" in m and "normal_tile" in m:
                removed.append(k)
                m.pop("normal_tile")
    spec["probe_heights"] = (
        {
            k: m["height_field"]
            for k, m in spec["materials"].items()
            if "height_field" in m
        }
        if "--height" in sys.argv
        else {}
    )
    assert not (flat and spec["probe_heights"])
    dest = BUILD / (scene + ".json")
    dest.write_text(json.dumps(spec))
    proof = {
        "rev": REV,
        "cpu": CPU_REV,
        "loader": BRIDGE,
        "scene": scene,
        "files": saved,
        "height_fields": spec["probe_heights"],
        "diagnostic_skip_height": removed,
        "diagnostic_disable_mirror": direct,
        "cycles": spec["probe_cycles"],
        "width": w,
        "height": h,
        "seed": SEEDS,
        "spp": SPP,
        "source_width": spec["width"],
        "source_height": spec["height"],
        "triangles": tris,
    }
    (d / (scene + ".json")).write_text(json.dumps(proof, indent=2) + "\n")
    return folder, dest


def collect(d, base, flat=False, direct=False):
    d.mkdir(parents=True, exist_ok=True)
    all_rows = []
    totals = []
    exe = cpu.TARGET / "release/examples/hops141"
    for scene, (w, h, _) in SCENES.items():
        folder, dest = prepare(d, base, scene, flat, direct)
        for s in SEEDS:
            raw = BUILD / f"{scene}-{s}.f32"
            env = {
                **cpu.ENV,
                "NB_RENDER_CORE": "1",
                "BENCH_DUMP_LINEAR": str(raw),
            }
            # Presence-only switches must not force the strict profile.
            env.pop("NB_PHYSICS_REFERENCE")
            if direct:
                env["NB_PHYSICS_CONNECT"] = "0"
            p = subprocess.run(
                [exe, folder, dest, str(w), str(h), str(SPP), str(s)],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                check=True,
            )
            arr = np.array(
                json.loads(
                    next(
                        l[7:] for l in p.stdout.splitlines() if l.startswith("VISITS ")
                    )
                ),
                dtype=np.int64,
            ).reshape(2, 64, len(FIELDS))
            assert (arr[:, 0, 0] == w * h * SPP).all() and (arr[:, 63] == 0).all()
            assert np.array_equal(arr[:, :, 14], arr[:, :, 17:22].sum(2))
            for field in [0, 1, 2, 3, 4, 9, 11, 12, 13, *range(14, 23)]:
                assert np.array_equal(arr[0, :, field], arr[1, :, field])
            for field in [5, 6, 7, 8, 10, 23]:
                assert (arr[0, :, field] >= arr[1, :, field]).all()
            assert raw.stat().st_size == w * h * 12
            for variant, counts in zip(["control", "early"], arr, strict=True):
                meta = {"scene": scene, "variant": variant, "seed": s}
                for hop, r in enumerate(counts):
                    if r[0]:
                        all_rows.append(
                            {**meta, "hop": hop, **dict(zip(FIELDS, r, strict=True))}
                        )
                totals.append(
                    {
                        **meta,
                        "paths": w * h * SPP,
                        "rgb_sha256": pm.digest(raw),
                        **dict(zip(FIELDS, counts.sum(0), strict=True)),
                    }
                )
            print(scene, s, arr.sum(1)[:, [0, 5, 6, 8, 9, 10, 12]].tolist(), flush=True)
    save(d / "hops.csv", all_rows)
    save(d / "totals.csv", totals)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        assert sys.argv[1] == "run"
        collect(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            "--flat" in sys.argv,
            "--direct" in sys.argv,
        )

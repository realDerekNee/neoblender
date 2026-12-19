"""Check the opaque fused path at the reported Sobol offsets, in a disposable build only."""

import sys
from pathlib import Path

d = Path(sys.argv[1]) / "crates/neoblender-render/src"
assert d.resolve().is_relative_to(Path("target/single").resolve())
host = d / "metal_pt.rs"
shader = d / "metal_pt.metal"
assert not host.is_symlink() and not shader.is_symlink()
s = shader.read_text()


def once(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


sig = "inline bool path_step(thread const Accels &accel, thread const Ctx &c, thread PathState &st, thread Sampler &s)"
once(
    sig,
    """// Check bits rather than isfinite under the normal fast-math compile.
inline bool rt_bad(float3 v) {
    return any((as_type<uint3>(v) & 0x7fffffffu) >= 0x7f800000u);
}
inline bool rt_bad_ray(float3 o, float3 d) {
    return rt_bad(o) || rt_bad(d) || all((as_type<uint3>(d) & 0x7fffffffu) == 0u);
}
"""
    + sig[:-1]
    + ", thread uint3 &counts, thread uint3 &errors)",
)
hit = "        HitG h = beauty_hit(accel, c, o, d, incoming_skip);"
once(
    hit,
    """        counts.x++;
        errors.x += uint(rt_bad_ray(o,d));
"""
    + hit
    + """
        errors.z += uint(h.hit && (rt_bad(float3(h.t,h.u,h.v)) || h.t<0.f || h.tri>=P.n_opaque));""",
)
shadow = "                        float vis = shadow_tr(accel, c, p, so, ls.dir, tmax, h.tri, MAX_TRANSPARENT-st.n_transp);"
once(
    shadow,
    """                        counts.y++;
                        errors.y += uint(rt_bad_ray(so,ls.dir) || as_type<uint>(tmax)>0x7f800000u || tmax==0.f);
"""
    + shadow,
)
loop = "while (path_step(A, c, st, s)) {}"
assert s.count(loop) == 2
s = s.replace(loop, "uint3 counts=0u,errors=0u; while (path_step(A,c,st,s,counts,errors)) {}", 1)
once(loop, "while (path_step(A,c,st,s,counts,errors)) {}\n            counts.z=max(counts.z,st.guard);")
once("    float3 class_a = float3(0.f);", "    uint3 counts=0u,errors=0u;\n    float3 class_a = float3(0.f);")
once(
    "    if (P.sample_start == 0u && !(P.guide_mode & 0x100u)) {\n        acc_c[idx] = float4(sc, sum_lum2);\n        acc_a[idx] = float4(sa, n_done);\n        acc_n[idx] = float4(sn, sum_depth);",
    "    if (P.sample_start == 0u && !(P.guide_mode & 0x100u)) {\n        acc_c[idx] = float4(sc, sum_lum2);\n        acc_a[idx] = float4(float3(counts), n_done);\n        acc_n[idx] = float4(float3(errors), sum_depth);",
)
shader.write_text(s)
s = host.read_text()
key = "    if progress.stride != 0 && s0 < spp {"
once(
    key,
    """    assert!(dbg && spp == 2 && s0 == 2 && params.sample_start == 0);
    assert!(!textured && !use_wf && !has_transparent && !has_transmission && !has_volume);
    // The debug block above waited for every trace. Neither guide buffer
    // has been passed to the separate ideal-guide stage yet.
    let a = unsafe { std::slice::from_raw_parts(acc_a.contents().as_ptr() as *const [f32; 4], npx) };
    let n = unsafe { std::slice::from_raw_parts(acc_n.contents().as_ptr() as *const [f32; 4], npx) };
    let mut totals = [0u64; 6];
    for (c,b) in a.iter().zip(n) {
        assert!(c[3] == 2. && c[0] >= 2. && c[2] >= 1. && c[2] <= 64.);
        totals[0]+=c[0] as u64;
        totals[1]+=c[1] as u64;
        totals[2]=totals[2].max(c[2] as u64);
        for i in 0..3 {totals[3+i]+=b[i] as u64;}
    }
    eprintln!("rt-input-check {:?}", totals);
"""
    + key,
)
host.write_text(s)

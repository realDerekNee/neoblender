"""Patch an archived copy only. Bound both Sobol ranges and submitted path counts."""

import sys
from pathlib import Path

d = Path(sys.argv[1]) / "crates/neoblender-render/src"
assert d.resolve().is_relative_to(Path("target/single").resolve())
host, shader = d / "metal_pt.rs", d / "metal_pt.metal"
assert not host.is_symlink() and not shader.is_symlink()
s = shader.read_text()


def once(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


once("i < 20u; i++) ctrl[i] = 0u;", "i < 32u; i++) ctrl[i] = 0u;")
once(
    "kernel void wf_intersect(",
    """
// Counters are independent of all queue and indirect dispatch fields 0..19.
// Bitwise checks survive fast math and treat a positive infinite tmax as legal.
inline bool broken(float3 x) {
    return any((as_type<uint3>(x) & 0x7fffffffu) >= 0x7f800000u);
}
inline bool bad_segment(float3 o, float3 d) {
    return broken(o) || broken(d) || all((as_type<uint3>(d)&0x7fffffffu)==0u);
}
inline void count_check(device atomic_uint *ctrl, uint slot, bool lane) {
    uint n=simd_sum(uint(lane));
    if(simd_is_first() && n) atomic_fetch_add_explicit(&ctrl[slot],n,memory_order_relaxed);
}
kernel void wf_intersect(""",
)
once(
    """        pid = q_in[tid];
        WfRay r = rays[pid];""",
    """        pid = q_in[tid];
        uint limit=P.width*P.height*P.sample_count;
        if (pid>=limit || n_act>limit) {
            atomic_fetch_add_explicit(&ctrl[24],1u,memory_order_relaxed);
            return;
        }
        WfRay r = rays[pid];
        count_check(ctrl,20,true);
        uint sid=as_type<uint>(r.o_skip.w);
        bool bad_source=sid!=0xffffffffu && (sid&SURFACE_TRI_MASK)>=P.n_opaque;
        if(bad_source || bad_segment(r.o_skip.xyz,r.d_len.xyz)) {
            atomic_fetch_add_explicit(&ctrl[21],1u,memory_order_relaxed);
            hits[pid]=float4(INFINITY,0.f,0.f,as_type<float>(0xffffffffu));
            return;
        }""",
)
once(
    """        pid = q_in[tid];
        WfRay wr = rays[pid];""",
    """        pid = q_in[tid];
        if (pid>=P.width*P.height*P.sample_count) return;
        WfRay wr = rays[pid];""",
)
once(
    "        uint sample_index = ws.meta.y;",
    """        uint sample_index = ws.meta.y;
        uint hindex=as_type<uint>(wh.w);
        if (hindex!=0xffffffffu && (hindex>=P.n_opaque || wh.x<0.f || broken(wh.xyz))) {
            atomic_fetch_add_explicit(&ctrl[22],1u,memory_order_relaxed);
            return;
        }
        uint first=(P.guide_mode>>16)+P.sample_start;
        if (pixel_idx>=P.width*P.height || sample_index<first || sample_index>=first+P.sample_count) {
            atomic_fetch_add_explicit(&ctrl[23],1u,memory_order_relaxed);
            return;
        }
        count_check(ctrl,28,hindex!=0xffffffffu);
        count_check(ctrl,29,hindex!=0xffffffffu && wh.x==0.f);
        count_check(ctrl,30,broken(ws.tp_mis.xyz));""",
)
once(
    "        uint guard = (z >> 10) & 0xffu;",
    """        uint guard = (z >> 10) & 0xffu;
        uint deepest=simd_max(guard);
        if(simd_is_first())atomic_fetch_max_explicit(&ctrl[27],deepest,memory_order_relaxed);""",
)
once(
    "    uint slane = (emit_shadow ? 1u : 0u)",
    """    count_check(ctrl,25,emit_shadow);
    if (emit_shadow && (bad_segment(sh.so_tmax.xyz,sh.d_pid.xyz) ||
            as_type<uint>(sh.so_tmax.w)>0x7f800000u || sh.so_tmax.w==0.f ||
            as_type<uint>(sh.d_pid.w)!=pid)) {
        atomic_fetch_add_explicit(&ctrl[26],1u,memory_order_relaxed);
        emit_shadow=false;
    }
    uint slane = (emit_shadow ? 1u : 0u)""",
)
shader.write_text(s)
s = host.read_text()
marker = "    let mut passes = Passes::new(attempt, dbg || profile_passes, reference, progress.backed_off);"
once(
    marker,
    """    let base=std::env::var("NB_REPLAY_OFFSET").unwrap().parse::<u32>().unwrap();
    assert!(core && use_wf && details.is_some() && !has_volume && !has_transparent);
    assert!(!profile_passes && adaptive.is_none() && !textured && params.guide_mode>>16 == 0);
    assert_eq!((win.film_w,win.film_h,win.x),(640,360,0));
    assert!((win.y==0 && npx==230400 && spp==3 && [7668,7671,7674].contains(&base)) ||
            (win.y==120 && npx==25600 && spp==7 && (1638..1701).step_by(7).any(|x|x==base)));
    params.guide_mode |= base<<16;
"""
    + marker,
)
assert s.count("ctrl: mk(96)?,") == 2
s = s.replace(
    "ctrl: mk(96)?,",
    """ctrl: dev.newBufferWithLength_options(128, MTLResourceOptions::StorageModeShared)
                    .ok_or("replay control buffer")?,""",
    1,
)
once(
    """            passes.submitted(cb)?;
            if profile_passes {
                pass_labels.push(0usize);""",
    """            passes.submitted(cb)?;
            passes.finish()?;
            let counters=unsafe{std::slice::from_raw_parts(wf.ctrl.contents().as_ptr() as *const u32,32)};
            eprintln!("ring-check {} {} {:?}",base+params.sample_start,params.sample_count,&counters[20..31]);
            assert!(counters[20] >= (lanes as u32)*params.sample_count);
            assert!([21,22,23,24,26,30].iter().all(|&i|counters[i]==0));
            if profile_passes {
                pass_labels.push(0usize);""",
)
host.write_text(s)

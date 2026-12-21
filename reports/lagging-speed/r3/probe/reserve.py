from pathlib import Path
import sys
S=Path(sys.argv[1])/'crates/neoblender-render/src'
def fix(file,edits):
    f=S/file;t=f.read_text()
    for a,b in edits:
        assert a in t,a
        t=t.replace(a,b,1)
    f.write_text(t)
fix('metal_pt.rs',[
('    check: Pso,\n    dilate: Pso,','    check: Pso,\n    reserve: Option<Buffer>,\n    dilate: Pso,'),
('            check,\n            dilate,','            check,\n            reserve: None,\n            dilate,'),
('        enc.setComputePipelineState(&self.check);','''        if let Some(map) = &self.reserve {
            unsafe {enc.setBuffer_offset_atIndex(Some(map), 0, 8);}
        }
        enc.setComputePipelineState(&self.check);'''),
('    let compact = (core || track_emitters || sparse)','''    let reserve = if !core && use_wf && adaptive.is_some() && !raster && !nodes && !nn && !textured
        && has_transmission && !has_volume && !has_transparent && !ctx.sharp_caustics && !ctx.delta_glass
        && progress.start == 0 && progress.stride == 0 && !attempt.recovering() && film_npx == npx
        && npx <= 4_194_304 && params.guide_mode == 0 && params.flight_guide == 0
        && params.replay_stride_minus_one==0 && authored && di==0 && !crate::pathtracer::physics_reference()
        && crate::pathtracer::reciprocal_bsdf() && ordinary_lobes(&mats)
        && neoblender_ir::envvar::var("STILL_LOBE_LIMIT").as_deref()==Ok("1")
        && neoblender_ir::envvar::var("STILL_SPECIALIZE").as_deref()!=Ok("1")
        && packed_lobe_limit(mats.iter().map(|m| (m.p1,m.flags,m.proc_)))!=0
        && neoblender_ir::envvar::var("CORE_PACK").as_deref()!=Ok("0")
    {
        neoblender_ir::envvar::var("STILL_RESERVE_FROM").ok().and_then(|x|x.parse::<u32>().ok())
            .filter(|v| *v>=64 && *v<spp && spp<=4096 && adaptive.is_some_and(|a|a.is_check(*v))).unwrap_or(0)
    } else {0};
    let reserve_mask=match neoblender_ir::envvar::var("STILL_RESERVE").as_deref() {
        Ok("reflect")=>1u32,Ok("through")=>2, _=>3,
    };
    let compact = (core || track_emitters || sparse || reserve>0)'''),
('            buf_with(dev, &[0u32; 24]).ok_or("still controls")?\n        };\n        // Caustic map','''            if reserve > 0 {
                if lobe_limit==0 || !compact || eye.is_some(){return Err("reserve needs a compact packed film".into());}
                params.replay_stride_minus_one = (reserve<<8) | (reserve_mask<<2);
                if dbg {eprintln!("nb: specular reserve from={reserve} mask={reserve_mask}");}
                buf_with(dev, &vec![0u32;24+npx]).ok_or("still reserve controls")?
            } else {
                buf_with(dev, &[0u32; 24]).ok_or("still controls")?
            }
        };
        // Caustic map'''),
('            let samples = if track_emitters {','            let samples = if track_emitters || reserve>0 {'),
('            let mut until = next_stop(s0);','            let mut until = if reserve>0 && s0>=reserve {spp} else {next_stop(s0)};'),
('            if let Some(a) = adaptive.filter(|_| check_now(s0)) {\n                debug_assert!(a.threshold > 0.);\n                let gpu = adaptive_gpu.as_ref().unwrap();','''            if let Some(a) = adaptive.filter(|_| (reserve==0 || s0<=reserve) && check_now(s0)) {
                debug_assert!(a.threshold > 0.);
                let gpu = adaptive_gpu.as_mut().unwrap();
                if reserve>0 && s0==reserve {
                    let lib=g.packed_lib.get().ok_or("missing packed library")?.as_ref().map_err(Clone::clone)?;
                    let f=lib.newFunctionWithName(&NSString::from_str("specular_reserve")).ok_or("missing reserve pass")?;
                    gpu.check=g.dev.newComputePipelineStateWithFunction_error(&f).map_err(|e|e.to_string())?;
                    gpu.reserve=Some(ctrl.clone());
                }''')])
fix('metal_pt.metal',[
('            // Two transmissions followed by another transmissive interface','''#ifdef NB_PACKED_LOBES
            // The packed still reserves exactly one optional word per pixel
            // between the 20 queue words and the final four fault counters.
            uint plan_end = P.replay_stride_minus_one >> 8;
            if (camera_ray && plan_end && P.sample_start + P.sample_count == plan_end &&
                (P.packed_refine >> 2) == 20u + P.width * P.height && m.base.w <= 0.10f) {
                bool trans = m.p1.z > 0.5f;
                bool glossy = m.p1.x > 0.5f || fabs(m.p1.y - 1.f) > 1.e-4f;
                if (trans || glossy)
                    atomic_fetch_or_explicit(ctrl + 20u + pixel_idx, trans ? 2u : 1u, memory_order_relaxed);
            }
#endif
            // Two transmissions followed by another transmissive interface'''),
('kernel void adaptive_check(constant Params &P [[buffer(0)]], device const float4 *sum [[buffer(1)]],','''#ifdef NB_PACKED_LOBES
kernel void specular_reserve(constant Params &P [[buffer(0)]],device const float4 *sum [[buffer(1)]],
    device const float4 *half_sum [[buffer(2)]],device const float4 *aov [[buffer(3)]],
    device const uint *active [[buffer(4)]],device uint *own [[buffer(5)]],
    device const uint *tags [[buffer(8)]],uint i [[thread_position_in_grid]]) {
    if(i>=P.width*P.height)return;
    if(!active[i]){own[i]=1u;return;}
    uint kind=tags[20u+i] & ((P.replay_stride_minus_one>>2u)&3u);
    float n=max(1.f,aov[i].w);
    float3 y=float3(.2126f,.7152f,.0722f);
    float mean=dot(sum[i].xyz,y)/n;
    float var=max(0.f,sum[i].w/n-mean*mean)/max(1.f,n-1.f);
    float diff=dot(abs(sum[i].xyz-2.f*half_sum[i].xyz),y)/n;
    float threshold=P.adaptive_threshold*P.adaptive_threshold;
    // Compare the variance of the mean, with a second split-sample check.
    bool glossy=(kind&1u) && (mean*mean<36.f*var || diff>.2f*mean);
    bool glass=(kind&2u) && (var>.35f*threshold*(mean+.25f) || diff*diff>threshold*(mean+.25f));
    own[i]=glossy || glass ? 0u:1u;
}
#endif
kernel void adaptive_check(constant Params &P [[buffer(0)]], device const float4 *sum [[buffer(1)]],''')])

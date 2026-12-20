"""Consult the independent guide's unfiltered first two moments before continuing the main paths."""


def add(core, edit, replace):
    file = core / "metal_temporal.rs"
    s = file.read_text()
    s = replace(
        s,
        "            let prior = self\n                .previous_guide",
        "            assert_eq!(std::mem::size_of::<MatG>()",
        """            // The guide was the immediately preceding trace. Its pool is not
            // overwritten until this synchronous classification completes.
            let (_,width,height)=guide.ok_or("missing independent error pilot")?;
            let pool=s.g.acc_pool.lock().map_err(|_|"guide moments")?;
            let work=pool.as_ref().ok_or("empty guide pool")?;
            assert!(work.cap_px >= (*width * *height) as usize);
            enc.setBuffer_offset_atIndex(Some(&work.acc_c),0,7);
            enc.setBuffer_offset_atIndex(Some(&work.acc_a),0,9);""",
    )
    file.write_text(s)
    file = core / "metal_temporal.metal"
    s = edit(
        file.read_text(),
        "device const packed_float3 *oldGuide [[buffer(7)]],",
        """device const float4 *moments [[buffer(7)]],device const float4 *traced [[buffer(9)]],""",
    )
    s = edit(s, "float lo=INFINITY, hi=0.f;", "float lo=INFINITY, hi=0.f, err2=0.f;")
    s = edit(
        s,
        "            lo=min(z,lo);",
        """            uint q=pt.y*dim.x+pt.x;
            float4 m=moments[q];
            float n=max(1.f,traced[q].w);
            float mean=dot(m.xyz,float3(.2126f,.7152f,.0722f))/n;
            float v=max(0.f,m.w/n-mean*mean);
            float scale=mean+.036f;
            err2+=min(.49f,v/(max(n-1.f,1.f)*scale*scale));
            lo=min(z,lo);""",
    )
    # Use the sign to store one extra bit while keeping the original integer fields exact.
    s = edit(
        s,
        "v.normal=half4(half3(unit),half(bits));",
        """bool noisy=err2>9.f*.30f*.30f;
        v.normal=half4(half3(unit),noisy?-half(bits+1u):half(bits));""",
    )
    s = s.replace("uint(a.normal.w)", "r14_bits(a)")
    s = edit(
        s,
        "inline float gloss_of(Surface a)",
        """inline uint r14_bits(Surface a) {
    return a.normal.w<0.h ? uint(-a.normal.w)-1u : uint(a.normal.w);
}
inline float gloss_of(Surface a)""",
    )
    s = edit(
        s, "    uint tier;\n    if(spec>", "    bool noisy=a.normal.w<0.h;\n    uint tier;\n    if(spec>"
    )
    s = edit(
        s,
        "boundary || curve>.009f || spec>.12f || risk>.60f",
        "boundary || curve>.009f || spec>.12f || risk>.60f || noisy",
    )
    file.write_text(s)

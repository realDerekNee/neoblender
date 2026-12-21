"""Build paired, TEST-ONLY light-proposal experiments. Restore the exact input on exit.
No defaults, materials, or scene-specific dispatch rules in the shipping renderer.
"""

from pathlib import Path
import subprocess, sys

base = Path("crates/neoblender-render/src")
rs = base / "metal_pt.rs"
ms = base / "metal_pt.metal"
host = rs.read_text()
metal = ms.read_text()
a = "    params.adaptive_threshold = adaptive_threshold;"
b = "    bool paired = P.precise_hit != 0u && P.n_sel == P.n_lights && P.n_sel <= MAX_LOCAL_LIGHTS;"
c = "    float t = 0.f, inv_pdf = 0.f;"
d = "    if (paired) return sample_emitter(c,pv,u,idx,1.f/float(P.n_sel),ls);"
assert all(s.count(key) == 1 for s, key in [(host, a), (metal, b), (metal, c), (metal, d)])
rust = host.replace(
    a,
    a + """
    #[cfg(test)]
    if let Ok(v) = std::env::var("NB_PROBE_PROPOSAL") {
        params.transport.padding = v.parse::<u32>().unwrap();
        assert!(params.transport.padding <= 4);
        eprintln!("nb: experimental volume proposal {v}");
    }
""",
)
cpp = (
    metal.replace(
        b,
        b + """
    uint experiment = paired && P.liquid_extent.w>0.f ? P.transport.pad1 : 0u;
    if (experiment>0u) paired=false;
""",
    )
    .replace(
        c,
        c + """
    // 1: independent uniform light, 2: local distribution. Both use the
    // original independent uniform segment dimension, as on the CPU.
    // 3: additionally integrate over the non-cavity intervals only.
    // 4: weight each active interval by its scattering / extinction.
    if (experiment>=3u && !FC_MESH_VOLUME) {
        float2 shell=medium_clip(P.shell_center.xyz,P.shell_extent.xyz,o,d,seg.y);
        if(shell.y>shell.x) {
            float2 wet=medium_clip(P.liquid_center.xyz,P.liquid_extent.xyz,o,d,seg.y);
            float3 len=float3(max(0.f,shell.x-seg.x),span_length(wet),max(0.f,seg.y-shell.y));
            float3 mass=len;
            if(experiment==4u) {
                float3 sigma=P.fog_color_density.xyz*P.fog_color_density.w;
                float3 ext=P.liquid_s.xyz+P.liquid_a.xyz;
                float3 before=exp(-sigma*len.x), middle=exp(-ext*len.y);
                // Lower bound avoids losing support due to short spans or rounding.
                mass=float3(maxc(1.f-before),maxc(before*P.liquid_s.xyz/max(ext,1e-30f)*(1.f-middle)),
                            maxc(before*middle*(1.f-exp(-sigma*len.z))));
                if(maxc(mass)>0.f)mass+=maxc(mass)*1e-4f*len/maxc(len);
                else mass=len;
            }
            float total=mass.x+mass.y+mass.z;
            if(total<=0.f)return false;
            float r=u1*total;
            uint k=r<mass.x?0u:(r<mass.x+mass.y?1u:2u);
            if(mass[k]<=0.f)k=mass.y>0.f?1u:0u;
            float start=k==0u?seg.x:(k==1u?wet.x:shell.y);
            float cdf=k==0u?0.f:(k==1u?mass.x:mass.x+mass.y);
            t=start+len[k]*saturate((r-cdf)/mass[k]);
            inv_pdf=total*len[k]/mass[k];
        }
    }
""",
    )
    .replace(d, d.replace("if (paired)", "if (paired || experiment==1u)"))
)
if __name__ == "__main__":
    try:
        rs.write_text(rust)
        ms.write_text(cpp)
        subprocess.run(["bash", "bench/volume/v12/build.sh", sys.argv[1], "test"], check=True)
    finally:
        for p, proposed, original in [(rs, rust, host), (ms, cpp, metal)]:
            if p.read_text() == proposed:
                p.write_text(original)
            assert p.read_text() == original

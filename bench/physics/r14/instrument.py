"""Generate an isolated, tagged WF binary from the frozen snapshot. Never edit the checkout."""
from build import *

# One immutable incoming tag per vertex, also read by its deferred shadow.
FIELDS=("T0 T1 T2 T3 T4 T5 T6 T7plus TIR Exit Exit2 DG DT D NEE firstT glossy "
        "T4plusTIR T4plusExit2 T4plusDG reflectIn TIR_DG exitNoTIR D_noGlass "
        "exitRR exitKilled nExit nTIR nDG table nonzero hi01 total n "
        "T4pure firstR_DG firstT_DG t4noTirDG exit2TIR t4TIR_DG").split()
assert len(FIELDS)==40
def once(s,f,t):
    assert s.count(f)==1,(s.count(f),f)
    return s.replace(f,t)
def shader(s):
    # Preserve sampling and path weight. Tap the actual transmitted cosine returned by
    # fresnel_dielectric for both sharp and blurred glass, never infer TIR from glossy count.
    for fun,expected in [("sample_delta_glass",1),("sample_closure",2)]:
        i=s.index("inline bool "+fun+"(")
        j=s.index("\n}",i)+2
        orig=s[i:j]
        tap=once(orig,fun+"(","audit_"+fun+"(")
        tap=once(tap,"thread uint &label)","thread uint &label,thread bool &tir)")
        import re
        tap,n=re.subn(r"(float2 fc = fresnel_dielectric\([^\n;]+\);)",r"\1 tir=(l.kind==K_GLASS && fc.y==0.f);",tap)
        assert n==expected
        s=s[:j]+"\n"+tap+"\n"+s[j:]
    s=once(s,"struct WfOut {","struct WfOut {\n    uint4 audit;\n    float bins[40];")
    s=once(s,"struct WfShadow {","""
inline void audit_add(device WfOut &o, float3 c, bool nee) {
    float x=(c.x+c.y+c.z)/3.f;
    uint b=o.audit.y,t=o.audit.z;
    bool tir=(b&2u), dg=(b&16u), ext=(b&4u), twice=(b&8u), ft=(b&1u);
    o.bins[min(t,7u)] += x;
    if (tir) o.bins[8]+=x;
    if (ext) o.bins[9]+=x;
    if (twice) o.bins[10]+=x;
    if (dg) o.bins[11]+=x;
    if (b&128u) o.bins[12]+=x;
    if (b&64u) o.bins[13]+=x;
    if (nee) o.bins[14]+=x;
    if (ft) o.bins[15]+=x;
    if (o.audit.w) o.bins[16]+=x;
    if (t>=4u && tir) o.bins[17]+=x;
    if (t>=4u && twice) o.bins[18]+=x;
    if (t>=4u && dg) o.bins[19]+=x;
    if (b&32u) o.bins[20]+=x;
    if (tir && dg) o.bins[21]+=x;
    if (ext && !tir) o.bins[22]+=x;
    if ((b&64u) && !dg) o.bins[23]+=x;
    if (t>=4u && !tir && !dg) o.bins[34]+=x;
    if (!ft && dg) o.bins[35]+=x;
    if (ft && dg) o.bins[36]+=x;
    if (t>=4u && !tir && dg) o.bins[37]+=x;
    if (twice && tir) o.bins[38]+=x;
    if (t>=4u && tir && dg) o.bins[39]+=x;
}
struct WfShadow {""")
    state="outs[pid].nrm = half4(0.0h, 0.0h, 0.0h, 65000.0h);"
    s=s.replace(state,state+"""
            outs[pid].audit=0u;
            for(uint q=0u;q<40u;q++)outs[pid].bins[q]=0.f;""")
    assert s.count("outs[pid].L.xyz += cc;")==2
    s=s.replace("outs[pid].L.xyz += cc;","outs[pid].L.xyz += cc; audit_add(outs[pid],cc,true);")
    a,b=s.split("kernel void wf_shade(")
    f="float3 L_add = float3(0.0f);"
    b=once(b,f,f+"""
        outs[pid].audit.yzw = uint3(outs[pid].audit.x,n_trans,n_gloss);""")
    b=once(b,"if (rr && !survive_surface(tp, s, interval_mass)) break;","""
            bool glass14 = m.p1.z > WEIGHT_CUTOFF;
            bool exit14 = glass14 && backfacing && n_trans>0u;
            if (rr && exit14) outs[pid].bins[24]+=1.f;
            if (rr && !survive_surface(tp, s, interval_mass)) {
                if(exit14)outs[pid].bins[25]+=1.f;
                break;
            }
            bool tir14=false;""")
    for f in ["sample_delta_glass(cl, wi, u, wo, f, pdf, label)",
              "sample_closure(c, cl, wi, u_bsdf, p, P.glass_guide, wo, f, pdf, label)"]:
        b=once(b,f,"audit_"+f[:-1]+",tir14)")
    f="tp *= f * (1.0f / pdf);"
    b=once(b,f,"""
            bool tx14 = label!=L_DIFFUSE && label!=L_GLOSSY && label!=L_MIRROR;
            uint bits14=outs[pid].audit.x;
            if (camera_ray && tx14)bits14|=1u;
            if (glass14) {
                if (single)outs[pid].bins[29]+=1.f;
                if (!tx14 && tir14) { bits14|=2u; outs[pid].bins[27]+=1.f; }
                if (backfacing && !tx14 && !tir14) bits14|=32u;
                if (backfacing && tx14) {
                    if (bits14&4u)bits14|=8u;
                    bits14|=4u; outs[pid].bins[26]+=1.f;
                }
                if (bits14&64u) {
                    bits14|=16u; if(tx14)bits14|=128u;
                    outs[pid].bins[28]+=1.f;
                }
            }
            if (label==L_DIFFUSE)bits14|=64u;
            outs[pid].audit.x=bits14;
            """+f)
    f="outs[pid].L.xyz += L_add * weight;"
    b=once(b,f,f+" audit_add(outs[pid],L_add*weight,false);")
    f="n_done += 1.0f;"
    b=b.replace(f,f+"""
            device float *dst=(device float *)(acc_c+2u*P.width*P.height)+idx*40u;
            for(uint q=0u;q<40u;q++)dst[q]+=o.bins[q];
            float x14=(c.x+c.y+c.z)/3.f;
            if (x14>0.f)dst[30]+=1.f;
            if (x14>0.1f)dst[31]+=1.f;
            dst[32]+=x14;
            dst[33]+=1.f;""",1)
    return a+"kernel void wf_shade("+b

def host(s):
    for key in ["p.outs.length() < need_paths * 32","let outs = mk(need_paths * 32","outs: mk(need_paths * 32"]:
        s=once(s,key,key[:-2]+"208")
    f="batch = film_batch.max(max_b / film_batch * film_batch);"
    s=once(s,f,"let max_b=max_b.min(32);\n        "+f)
    f="(npx * if guide { 32 } else { 16 }).max(16) + path_bytes + tail_bytes;"
    s=once(s,f,f[:-1]+" + npx * (32+40*4);")
    s=once(s,"if path_bytes != 0 {","""
    assert_eq!(path_bytes,0);
    unsafe { std::ptr::write_bytes(acc_c.contents().as_ptr().cast::<u8>().add(npx*32),0,npx*40*4); }
    if path_bytes != 0 {""")
    s=once(s,"if let Some(root) = &g.path_log {","""
    if let Ok(dir)=std::env::var("AUDIT14_OUT") {
        let data=unsafe{std::slice::from_raw_parts(acc_c.contents().as_ptr().cast::<u8>().add(npx*32),npx*40*4)};
        std::fs::write(std::path::Path::new(&dir).join(format!("tag-{seed}.bin")),data).map_err(|e|e.to_string())?;
    }
    if let Some(root) = &g.path_log {""")
    return s
def make():
    target=U/"tags"
    shutil.copytree(U/"base",target,dirs_exist_ok=True)
    r=target/"crates/neoblender-render/src"
    for name,change in [("metal_pt.metal",shader),("metal_pt.rs",host)]:
        p=r/name
        p.write_text(change(p.read_text()))
    build("tags",target)
if __name__=="__main__":make()

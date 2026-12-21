"""Second independent check: record each fixed-spp draw and the events leading to strong contributions."""
from instrument import shader,host,once
from build import *

def full_trace(s):
    s=shader(s)
    s=once(s,"uint4 audit;","uint4 audit;\n    uint4 steps;")
    s=s.replace("outs[pid].audit=0u;","outs[pid].audit=0u; outs[pid].steps=0u;")
    a,b=s.split("kernel void wf_shade(")
    f="outs[pid].audit.x=bits14;"
    b=once(b,f,f+"""
            // Each nibble classifies the outgoing scatter. Zero is unused.
            uint ev = label==L_DIFFUSE ? 11u : (tx14?13u:12u);
            if (glass14) {
                ev = tx14 ? (backfacing?2u:1u) : (tir14?5u:(backfacing?4u:3u));
                if(m.p1.y<1.44f)ev+=5u;
            }
            if (bounce<8u) outs[pid].steps.x |= ev<<(bounce*4u);
            else if (bounce<16u) outs[pid].steps.y |= ev<<((bounce-8u)*4u);
            else outs[pid].steps.w+=65536u;""")
    for typ,expr in enumerate(["clt","tp * le * w","tp * cl.emission * w"],1):
        line=f"add_clamped(P, L_add, {expr}, int(bounce) - 1);"
        b=once(b,line,line+"""
                if (avg3("""+expr+""")>0.1f) {
                    outs[pid].steps.z="""+str(typ)+"""u|(bounce<<8);
                    outs[pid].steps.w+=1u;
                }""")
    f="dst[33]+=1.f;"
    b=once(b,f,f+"""
            uint si14=P.sample_start+k;
            if (si14<320u) {
                device uint *samples=(device uint *)(acc_c+12u*P.width*P.height)
                                    +(idx*320u+si14)*7u;
                samples[0]=as_type<uint>(c.x); samples[1]=as_type<uint>(c.y);
                samples[2]=as_type<uint>(c.z);
                samples[3]=o.steps.x; samples[4]=o.steps.y;
                samples[5]=o.steps.z; samples[6]=o.steps.w;
            }""")
    return a+"kernel void wf_shade("+b
def records(s):
    s=host(s)
    for token in ("p.outs.length() < need_paths * 208","let outs = mk(need_paths * 208","outs: mk(need_paths * 208"):
        s=once(s,token,token[:-3]+"224")
    s=once(s,"npx * (32+40*4);","npx * (32+40*4+320*7*4);")
    s=once(s,"assert_eq!(path_bytes,0);","""assert_eq!(path_bytes,0);
    assert_eq!(spp,320);
    assert!(npx<4800);
    unsafe{std::ptr::write_bytes(acc_c.contents().as_ptr().cast::<u8>().add(npx*192),255,npx*320*7*4);}""")
    s=once(s,"let data=unsafe{std::slice::from_raw_parts(acc_c.contents().as_ptr().cast::<u8>().add(npx*32),npx*40*4)};",
        "let data=unsafe{std::slice::from_raw_parts(acc_c.contents().as_ptr().cast::<u8>().add(npx*192),npx*320*7*4)};")
    return s
if __name__=="__main__":
    target=U/"sequence"
    shutil.copytree(U/"base",target,dirs_exist_ok=True)
    r=target/"crates/neoblender-render/src"
    for name,change in [("metal_pt.metal",full_trace),("metal_pt.rs",records)]:
        p=r/name
        p.write_text(change(p.read_text()))
    build("sequence",target)

"""Build a separate single-pixel probe from the exact R8 material port."""
from pathlib import Path
import os
import runpy
import subprocess as sp
import sys
import tarfile
import numpy as np

from prepare import ROOT, WORK

REVISION = "db9cb7bcfe1063790c8118ee230c7f18be32481a"
TREE = WORK / "diagnostic"
BIN = WORK / "trace"
AOV = ROOT / "target/r8/neo64/actual-rr-hair"
SPP = 8192


def once(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


PIXELS = [(174,104),(67,15),(116,12),(81,19),(80,20),(81,18),(80,19),(67,20),(77,16),(22,6)]


def adapt(x, y, many=False):
    assert 0 <= x < 228 and 0 <= y < 128
    TREE.mkdir(exist_ok=True)
    with sp.Popen(["git", "archive", REVISION, "crates", "Cargo.lock", "Cargo.toml"], stdout=sp.PIPE) as p:
        with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
            tf.extractall(TREE, filter="data")
        assert p.wait() == 0
    # git archive sets historic mtimes. Invalidate shared Cargo fingerprints.
    for rel in ("crates/*/src/lib.rs", "crates/*/build.rs", "crates/*/examples/production.rs"):
        for path in TREE.glob(rel):
            path.touch()
    core = TREE / "crates/neoblender-render/src"
    shader, host = [core / ("metal_pt." + ext) for ext in ("metal", "rs")]
    s = shader.read_text()
    # Keep camera, seed, Sobol index, guide state and dispatch grouping identical.
    start = "    gid.y += P.sample_group;\n    if (gid.x >= P.width || gid.y >= P.height) return;"
    s = once(s, start, start+f"""
    if (gid.x != {x}u || gid.y != {y}u) {{
        if (P.sample_start == 0u) acc_c[gid.y * P.width + gid.x] = float4(0.f);
        return;
    }}""")
    # Capture the largest blue increment per path with the actual MIS terms.
    # The labels below are source line numbers in the pinned port.
    params = {
        4014: ("float4(0.f)", "float4(0.f)"),
        4061: ("float4(hit.pdf,hit.le.z,hit.dist,float(li))", "float4(w,lp,0.f,0.f)"),
        4092: ("float4(ls.pdf,ls.le.z,ls.dist,float(ls.group))",
               "float4(ph,float3(vis).z,vol_w.z,tr_med.z)"),
        4144: ("float4(w,le.z,0.f,0.f)", "float4(0.f)"),
        4508: ("float4(0.f)", "float4(0.f)"),
        4522: ("float4(w,cl.emission.z,0.f,float(h.tri))", "float4(0.f)"),
        4590: ("float4(winner.pdf,winner.le.z,winner.dist,float(winner.group))",
               "float4(mass,float3(vis).z,0.f,0.f)"),
        4642: ("float4(ls.pdf,ls.le.z,ls.dist,float(ls.group))",
               "float4(fe.z,float3(vis).z,w,tr_med.z)"),
    }
    for n, (a, b) in params.items():
        line = shader.read_text().splitlines()[n-1]
        assert "accumulate_path(" in line and line.endswith(");")
        scale = "" if n in (4092,4642) else ", 1.f"
        s = once(s, line, line[:-2]+f"{scale}, {n}.f, {a}, {b});")
    s = once(s, "struct PathState {", "struct PathState {\n    float4 peak, raw, light, terms, segment;")
    s = once(s, "    st.primary_volume=0.f;", """    st.primary_volume=0.f;
    st.peak=st.raw=st.light=st.terms=st.segment=float4(0.f);""")
    s = once(s, "                path_init(st,origin,camera_d);", """
                float4 peak=st.peak,raw=st.raw,light=st.light,terms=st.terms,segment=st.segment;
                path_init(st,origin,camera_d);
                st.peak=peak; st.raw=raw; st.light=light; st.terms=terms; st.segment=segment;""")
    s = once(s, """float3 cc, int bounce, float scale=1.f) {
    accumulate(c, group, st.L, cc/st.branch_mass, bounce, scale*st.branch_mass);""",
             """float3 cc, int bounce, float scale, float label, float4 light, float4 terms) {
    float prior=st.L.z;
    accumulate(c, group, st.L, cc/st.branch_mass, bounce, scale*st.branch_mass);
    if (st.L.z-prior>st.peak.x) {
        st.peak=float4(st.L.z-prior,label,float(bounce),scale);
        st.raw=float4(cc.z,st.branch_mass,st.tp.z,st.mis_pdf);
        st.light=light; st.terms=terms;
        st.segment=float4(st.o,float(st.n_vol));
    }""")
    idx = x + y * 228
    # 24576 slots, skipping the one used by the target pixel itself.
    write = "            sc += st.L; sa += st.albedo; sn += st.normal;"
    s = once(s, write, f"""
            if (si<8192u) {{
                uint a=si+uint(si>={idx}u);
                uint b=si+8192u+uint(si+8192u>={idx}u);
                uint q=si+16384u+uint(si+16384u>={idx}u);
                acc_a[a]=float4(st.L,float(si+1u)); acc_n[a]=st.peak;
                acc_a[b]=st.raw; acc_n[b]=st.light;
                acc_a[q]=st.terms; acc_n[q]=st.segment;
            }}
"""+write)
    s = once(s, "struct Ctx {", """struct Ctx {
    device float4 *details;
    uint sample_id;""")
    s = once(s, "struct LightSample {", "struct LightSample { uint which; float selection;")
    s = once(s, "    out.hidden = 0u;\n    out.reference_ratio", """    out.which=idx;
    out.selection=psel;
    out.hidden = 0u;
    out.reference_ratio""")
    point = "            while (path_step(A, c, st, s, incident)) {"
    s = once(s, point, """            c.details=acc_n+24577u;
            c.sample_id=si;
            if(si==0u)c.details[0]=float4(0.f);
"""+point)
    pos = "                                accumulate_path(c, ls.group, st, st.tp * tr_med * fe.xyz"
    s = once(s, pos, """                                if (fe.z>10.f && fe.z>c.details[0].x) {
                                    device float4 *a=c.details;
                                    a[0]=float4(fe.z,fe.w,float(c.sample_id),float(ls.which));
                                    a[1]=float4(wi,float(cl.n)); a[2]=float4(ls.dir,float(ls.mis));
                                    a[3]=float4(p,float(h.tri)); a[4]=float4(cl.ng,float(c.tris[h.tri].mat));
                                    a[5]=float4(ls.selection,correction,w,ls.dist);
                                    a[6]=float4(ls.le,ls.pdf);
                                    for (uint j=0u;j<min(cl.n,8u);++j) {
                                        Lobe l=cl.lobes[j];
                                        uint k0=7u+7u*j;
                                        a[k0]=float4(l.n,l.alpha);
                                        a[k0+1]=float4(l.weight,l.eta);
                                        a[k0+2]=float4(l.tint,float(l.kind));
                                        a[k0+3]=compensated_lobe(cl,l,wi,ls.dir,dot(cl.ng,ls.dir)<0.f);
#ifdef NB_NODES
                                        a[k0+4]=l.axis;
                                        a[k0+5]=float4(l.spec,l.sw);
                                        a[k0+6]=float4(l.film,l.source_glass_alpha,float(l.multiple));
#endif
                                    }
                                }
"""+pos)
    if many:
        # Each selected thread owns a disjoint block of the otherwise unused AOVs.
        # Save the brightest single sample, keeping every sample in acc_c.
        assert len(PIXELS)*64 < min(xx+yy*228 for xx,yy in PIXELS)
        select = "    uint slot=0xffffffffu;\n"+"".join(
            f"    if (gid.x=={xx}u && gid.y=={yy}u) slot={i}u;\n" for i,(xx,yy) in enumerate(PIXELS))
        s=once(s, f"    if (gid.x != {x}u || gid.y != {y}u) {{", select+"    if (slot==0xffffffffu) {")
        s=once(s,"c.details=acc_n+24577u;","c.details=acc_n+64u*slot;")
        s=once(s,"    device float4 *details;","    device float4 *details;\n    device float4 *continuation;")
        s=once(s,"c.details=acc_n+64u*slot;","""c.details=acc_n+64u*slot;
            c.continuation=acc_a+64u*slot+6u;
            if(si==0u)c.continuation[0]=float4(0.f);""")
        marker="""        pdf *= 1.f-null_prob;
        st.tp *= f * (1.0f / pdf);"""
        s=once(s,marker,"""        float incoming=st.tp.z;
        float source_pdf=pdf;
"""+marker+"""
        if (st.bounce==0u && st.tp.z>100.f && st.tp.z>c.continuation[0].x) {
            device float4 *r=c.continuation;
            r[0]=float4(st.tp.z,incoming,float(c.sample_id),float(label));
            r[1]=float4(f,pdf); r[2]=float4(wi,float(cl.n));
            r[3]=float4(wo,source_pdf); r[4]=float4(p,float(h.tri));
            r[5]=float4(cl.ng,float(c.tris[h.tri].mat));
            r[6]=float4(split_prob,null_prob,st.branch_mass,float(st.n_transp));
            for(uint j=0u;j<min(cl.n,7u);++j){
                Lobe l=cl.lobes[j];
                uint k0=7u+7u*j;
                r[k0]=float4(l.n,l.alpha);
                r[k0+1]=float4(l.weight,l.eta);
                r[k0+2]=float4(l.tint,float(l.kind));
                r[k0+3]=compensated_lobe(cl,l,wi,wo,dot(cl.ng,wo)<0.f);
#ifdef NB_NODES
                r[k0+4]=l.axis;
                r[k0+5]=float4(l.spec,l.sw);
                r[k0+6]=float4(l.film,l.source_glass_alpha,float(l.multiple));
#endif
            }
        }""")
        begin=s.index("            if (si<8192u) {")
        end=s.index(write,begin)
        s=s[:begin]+"""            device float4 *record=acc_a+64u*slot;
            if (si==0u || st.L.z>record[0].z) {
                record[0]=float4(st.L,float(si));
                record[1]=st.peak; record[2]=st.raw;
                record[3]=st.light; record[4]=st.terms; record[5]=st.segment;
            }
"""+s[end:]
    if not many:
        # Full sequence of throughput transitions on the high-energy area light path.
        marker="inline void accumulate_path(thread const Ctx &c, uint group, thread PathState &st,"
        s=once(s,marker,"""inline void log_weight(thread const Ctx &c,thread PathState &st, float label, float4 info) {
    if (c.sample_id!=4985u) return;
    device float4 *r=c.details+63;
    uint j=uint(r[0].x);
    if (j>=256u) return;
    r[1+2*j]=float4(label,st.tp.z,float(st.n_transp),float(st.bounce));
    r[2+2*j]=info;
    r[0].x=float(j+1u);
}

"""+marker)
        s=once(s,"if(si==0u)c.details[0]=float4(0.f);","if(si==0u){c.details[0]=float4(0.f);c.details[63]=float4(0.f);}")
        for line,after in [
            ("            st.tp/=survival;","log_weight(c,st,4070.f,float4(survival,t_geo,st.branch_mass,float(h.hit)));"),
            ("            st.tp *= tr_geo;","log_weight(c,st,4129.f,float4(tr_geo.z,t_geo,float(h.tri),st.branch_mass));"),
            ("                    st.tp*=ua<transparency?pass/transparency:float3(1.f/max(1.f-transparency,1.e-7f));",
             "log_weight(c,st,4245.f,float4(ua,transparency,pass.z,float(c.tris[h.tri].mat)));"),
            ("            st.tp*=null_throughput/null_prob;","log_weight(c,st,4652.f,float4(null_throughput.z,null_prob,float(c.tris[h.tri].mat),st.branch_mass));"),
            ("        st.tp *= f * (1.0f / pdf);","log_weight(c,st,4663.f,float4(f.z,pdf,split_prob,null_prob));"),
        ]:
            s=once(s,line,line+"\n        "+after)
        pos="                accumulate_path(c, l.group, st, clt, int(st.bounce) - 1,"
        s=once(s,pos,"                log_weight(c,st,4061.f,float4(hit.le.z,hit.dist,w,clt.z));\n"+pos)
    shader.write_text(s)
    read = "    let read = |b: &Buffer| -> Vec<[f32; 3]> {"
    host.write_text(once(host.read_text(), read, """    if let Some(path)=std::env::var_os("R9_TRACE") {
        assert_eq!(npx,228*128);
        let mut bytes=Vec::new();
        for buf in [&acc_a,&acc_n] {
            let v=unsafe {std::slice::from_raw_parts(buf.contents().as_ptr() as *const u8, 25153*16)};
            bytes.extend_from_slice(v);
        }
        std::fs::write(path,bytes).unwrap();
    }
"""+read))
    env = dict(os.environ,CARGO_TARGET_DIR=str(ROOT/".audit/target"))
    sp.run(["cargo","build","--offline","--release","-p","neoblender-render","--example","production"],
           cwd=TREE,env=env,check=True)
    import shutil
    shutil.copy2(Path(env["CARGO_TARGET_DIR"])/"release/examples/production",BIN)
    (WORK/"xy.txt").write_text("many" if many else f"{x} {y}")


def run(tag, seed):
    assert int(Path(os.environ["NB_BENCH_LOCK"]).read_text()) == os.getppid()
    mode = (WORK/"xy.txt").read_text()
    trace = WORK/(tag+".bin")
    os.environ.update(R8_LEASE="1", NB_DEBUG="1", NB_STILL_GLOBAL_LIGHTS="0", NB_R8_PASS="0",
                      R9_TRACE=str(trace), R8_SEED=seed, R8_RUNS="1")
    src = "bench/physics/r8/compare.py"
    sys.argv = [src, "target/r8/hair", str(WORK/"pixel"), str(BIN), tag, str(SPP), "actual-rr-hair"]
    runpy.run_path(src, run_name="__main__")
    raw = np.fromfile(trace, "<f4").reshape(2,-1,4)
    if mode == "many":
        replay = np.fromfile(WORK/f"pixel/actual-rr-hair/{tag}-0.aov","<f4",offset=8).reshape(3,128,228,3)[0]
        source = {"117":"e8192-0","158":"e8192-1","199":"extra8192-0","240":"extra8192-1"}[seed]
        actual = np.fromfile(AOV/(source+".aov"),"<f4",offset=8).reshape(3,128,228,3)[0]
        for j,(x,y) in enumerate(PIXELS):
            np.testing.assert_allclose(actual[y,x],replay[y,x],atol=1e-5,rtol=1e-5)
            print(seed,x,y,raw[0,64*j].round(4),raw[0,64*j+1].round(4),raw[1,64*j].round(4))
        return
    x,y = map(int, mode.split())
    data = np.delete(raw[:,:24577],x+228*y,axis=1).reshape(2,3,SPP,4)
    print("detail", raw[1,24577:24584+7*int(raw[1,24578,3])].tolist())
    assert np.all(data[0,0,:,3] == np.arange(1,SPP+1))
    image = np.fromfile(WORK/f"pixel/actual-rr-hair/{tag}-0.aov","<f4",offset=8).reshape(3,128,228,3)
    print("mean",data[0,0,:,:3].mean(axis=0,dtype=float),"actual",image[0,y,x])
    for i in np.argsort(-data[0,0,:,2])[:3]:
        print(i,data[:,:,i].tolist())


if __name__ == "__main__":
    if sys.argv[1]=="panel":
        adapt(174,104,True)
    elif sys.argv[1]=="seeds":
        for seed in sys.argv[2:]:
            run("sample"+seed,seed)
    elif sys.argv[1]=="build":
        adapt(*map(int,sys.argv[2:]))
    else:
        run(*sys.argv[1:])

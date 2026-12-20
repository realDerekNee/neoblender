"""Build a separate single-pixel probe from the exact R8 material port."""
from pathlib import Path
import os
import runpy
import subprocess as sp
import sys
import tarfile
import numpy as np

from prepare import ROOT, WORK, git

REVISION = "db9cb7bcfe1063790c8118ee230c7f18be32481a"
TREE = WORK / "diagnostic"
BIN = WORK / "trace"
AOV = ROOT / "target/r8/neo64/actual-rr-hair"
SPP = 8192


def once(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


def adapt(x, y):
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
    shader.write_text(s)
    read = "    let read = |b: &Buffer| -> Vec<[f32; 3]> {"
    host.write_text(once(host.read_text(), read, """    if let Some(path)=std::env::var_os("R9_TRACE") {
        assert_eq!(npx,228*128);
        let mut bytes=Vec::new();
        for buf in [&acc_a,&acc_n] {
            let v=unsafe {std::slice::from_raw_parts(buf.contents().as_ptr() as *const u8, 24640*16)};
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
    (WORK/"xy.txt").write_text(f"{x} {y}")


def run(tag, seed):
    assert int(Path(os.environ["NB_BENCH_LOCK"]).read_text()) == os.getppid()
    x,y = map(int, (WORK/"xy.txt").read_text().split())
    trace = WORK/(tag+".bin")
    os.environ.update(R8_LEASE="1", NB_DEBUG="1", NB_STILL_GLOBAL_LIGHTS="0", NB_R8_PASS="0",
                      R9_TRACE=str(trace), R8_SEED=seed, R8_RUNS="1")
    src = "bench/physics/r8/compare.py"
    sys.argv = [src, "target/r8/hair", str(WORK/"pixel"), str(BIN), tag, str(SPP), "actual-rr-hair"]
    runpy.run_path(src, run_name="__main__")
    raw = np.fromfile(trace, "<f4").reshape(2,-1,4)
    data = np.delete(raw[:,:24577],x+228*y,axis=1).reshape(2,3,SPP,4)
    print("detail", raw[1,24577:24584+7*int(raw[1,24578,3])].tolist())
    assert np.all(data[0,0,:,3] == np.arange(1,SPP+1))
    image = np.fromfile(WORK/f"pixel/actual-rr-hair/{tag}-0.aov","<f4",offset=8).reshape(3,128,228,3)
    print("mean",data[0,0,:,:3].mean(axis=0,dtype=float),"actual",image[0,y,x])
    for i in np.argsort(-data[0,0,:,2])[:3]:
        print(i,data[:,:,i].tolist())


if __name__ == "__main__":
    if sys.argv[1]=="build":
        adapt(*map(int,sys.argv[2:]))
    else:
        run(*sys.argv[1:])

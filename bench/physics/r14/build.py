"""Build original source trees separately. Probe variants live under target/r14 only."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess as sp,sys
J=Path(__file__).resolve().parent
R=J.parents[2]
U=R/"target/r14"
D=J/"evidence"
def read(p):return json.loads(p.read_text())
def dump(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
steps=read(J.parent/"r13/measurements/stages.json")["commits"]
def state():
    n=sum(int(sp.check_output(["du","-sk",p],text=True).split()[0])*1024 for p in [U,J])
    print("checkpoint",n,flush=True)
    assert n<2400000000 and shutil.disk_usage(U).free>1500000000
def build(label,source=None):
    sys.path.insert(0,str(J.parent/"r10"))
    import project,library
    i=int(label) if source is None else 0
    c=steps[i]
    folder=(U/("base" if not i else str(i))) if source is None else source
    if source is None and i: project.snapshot(folder,c["commit"])
    render=folder/"crates/neoblender-render"
    for k in ("build.rs","src/lib.rs","src/metal_pt.metal"):
        (render/k).touch(exist_ok=True)
    shutil.copy(J/"dark14.rs",render/"examples/dark14.rs")
    assert Path(os.environ["CARGO_TARGET_DIR"])==U/"target"
    sp.run(["nice","-n","13","cargo","build","--release","--offline","--locked","-j","4","-p","neoblender-render",
            "--example","dark14","--features","bench-linear"],cwd=folder,check=True)
    dest=U/("dark-"+label)
    shutil.copy(U/"target/release/examples/dark14",dest)
    h,sz,mt=library.measure(dest,(render/"src/metal_pt.metal").read_bytes())
    if source is None: assert mt==c["metal"],(mt,c["metal"])
    dump(D/("build-"+label+".json"),dict(label=label,base=c["commit"],example=sha(J/"dark14.rs"),
        binary=h,shader=sha(render/"src/metal_pt.metal"),library=mt,bytes=sz,original=source is None))
    print(label,h,mt,flush=True)
    state()
if __name__=="__main__":
    state()
    for key in sys.argv[1:]:build(key)

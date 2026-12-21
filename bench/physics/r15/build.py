"""Build in private snapshots under target/r15 with a shared dependency cache."""
import json,hashlib,subprocess as sp,sys,shutil,os
from pathlib import Path
J=Path(__file__).resolve().parent
E=J/"evidence"
R=J.parent.parent.parent
U=R/"target/r15"
FREEZE="556902f7f6995a235da414600b6c153308e971a6"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,j):p.write_text(json.dumps(j,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
def get(p):return json.loads(p.read_text())
def budget():
    n=sum(int(sp.check_output(["du","-sk",d]).split()[0])*1024 for d in (U,J))
    assert n<2350_000_000 and shutil.disk_usage(U).free>2_000_000_000,n
    return n
def compile_one(label,folder):
    sys.path.insert(0,str(J.parent/"r10"))
    import library
    assert Path(os.environ["CARGO_TARGET_DIR"])==U/"target"
    src=folder/"crates/neoblender-render"
    for p in ("src/metal_pt.metal","src/lib.rs","build.rs"):(src/p).touch(exist_ok=True)
    for program in ("gpu_bench", "dark14"):
        if program=="dark14":
            shutil.copyfile(J.parent/"r14/dark14.rs",src/"examples/dark14.rs")
        sp.run(["nice","-n","13","cargo","build","--offline","--locked","--release","-j","4","-p","neoblender-render",
                "--features","bench-linear","--example",program],cwd=folder,check=True)
        dest=U/f"{label}-{program}"
        shutil.copy(U/"target/release/examples"/program,dest)
        msl=src/"src/metal_pt.metal"
        h,size,lib=library.measure(dest,msl.read_bytes())
        if label=="base":assert lib==get(J.parent/"r14/evidence/build-0.json")["library"]
        save(E/f"{label}-{program}.json",dict(label=label,program=program,binary=h,shader=sha(msl),host=sha(src/"src/metal_pt.rs"),
              example=sha(src/"examples"/(program+".rs")),library=lib,size=size))
        print(program,h,lib,budget(),flush=True)
if __name__=="__main__":
    label=sys.argv[1]
    target=U/label
    if len(sys.argv)>2:
        sys.path.insert(0,str(J.parent/"r10"))
        import project
        project.snapshot(target,sys.argv[2])
    compile_one(label,target)

"""Run the fixed physics protocol on one exact integration commit without checking it out."""
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/"r10"))
import project
from project import sha, snapshot, instrument, compile_probe

STAGE=ROOT/"target/r11"
OUTPUT=HERE/"measurements"
C="crates/neoblender-render"
BASE="895895fee5191e88d6af7fd9be67a061c668112a"


def git(*args):
    return sp.check_output(["git",*args],cwd=ROOT,text=True).strip()


def dump(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def footprint():
    def size(p):
        if not p.exists(): return 0
        return int(sp.check_output(["du","-sk",p],text=True).split()[0])*1024
    allocated=size(STAGE)+size(HERE)
    free=shutil.disk_usage(ROOT).free
    print(time.strftime("%H:%M:%S"),"working bytes",allocated,"available",free,flush=True)
    if allocated>2_450_000_000 or free<1_200_000_000: raise RuntimeError("disk guard")
    return allocated


def lease():
    lock=Path(os.environ["NB_BENCH_LOCK"])
    assert lock.resolve()==ROOT.parent.parent/".gpu-bench.lock"
    assert int(lock.read_text())==os.getppid(), "GPU and Cycles CPU require a FIFO parent"


class Run:
    def __init__(self,ref):
        self.rev=git("rev-parse","--verify",ref+"^{commit}")
        self.key=self.rev[:12]
        self.work=STAGE/self.key
        self.outputs=OUTPUT/self.key
        self.src=self.work/"source"
        self.audit=self.work/"bin"
        self.name="p"+self.rev[:10]
        self.binary=self.audit/self.name
        self.record=self.outputs/"build.json"
        self.outputs.mkdir(parents=True,exist_ok=True)
        self.audit.mkdir(parents=True,exist_ok=True)
        project.WORK=self.work
        project.OUT=self.outputs
        project.AUDIT=self.audit
        project.REV=self.rev
        project.PROBE=self.name
        project.SRC=self.src

    def valid(self):
        m=json.loads(self.record.read_text())
        assert m["commit"]==self.rev
        assert m["objects"]["crates"]==git("rev-parse",self.rev+":crates")
        assert self.binary.with_suffix(".sha").read_text().strip()==self.rev
        assert all(sha(self.audit/k)==v for k,v in m["binaries"].items())
        return m

    def build(self,nodes=False):
        if self.record.exists() and self.binary.exists():
            m=self.valid()
            if not nodes or "production" in m["binaries"]:
                print("already built",self.key);return
        assert Path(os.environ["CARGO_TARGET_DIR"]).resolve()==STAGE/"target"
        footprint()
        snapshot(self.src,self.rev)
        render=self.src/C
        # Cargo can otherwise reuse a copy with the same package version from a different snapshot.
        for f in ("src/lib.rs","src/metal_pt.metal","build.rs","examples/production.rs"):
            assert (render/f).is_file()
            (render/f).touch(exist_ok=True)
        cargo=["cargo","test","--offline","--locked","-j","4","--release","-p","neoblender-render"]
        options=dict(cwd=self.src,check=True)
        result=sp.run(cargo+["--lib","--no-run","--message-format=json"],stdout=sp.PIPE,text=True,**options)
        rows=[json.loads(t) for t in result.stdout.splitlines()]
        tests=[r["executable"] for r in rows if r.get("executable") and r.get("profile",{}).get("test")
               and r["target"]["name"]=="neoblender_render"]
        assert len(tests)==1,tests
        shutil.copy(tests[0],self.audit/"libtests")
        if nodes:
            sp.run(["cargo","build",*cargo[2:],"--example","production"],**options)
            shutil.copy(STAGE/"target/release/examples/production",self.audit/"production")
        probe=self.work/"probe"
        probe.mkdir(exist_ok=True)
        instrument(self.src)
        shutil.copyfile(render/"examples/audit10.rs",probe/"instrument.rs")
        compile_probe(self.rev,self.src,self.binary)
        from library import measure
        shader=(render/"src/metal_pt.metal").read_bytes()
        _,size,digest=measure(self.binary,shader)
        if nodes: assert measure(self.audit/"production",shader)[1:]==(size,digest)
        keys=["crates","Cargo.toml","Cargo.lock","bench/core/dial.nb","bench/core/panels.nb",
              "bench/core/precision.nb","bench/core/precision_m.nb","bench/scenes/q02_caustics.nb"]
        result=dict(commit=self.rev,subject=git("log","-1","--format=%s",self.rev),
                    objects={k:git("rev-parse",self.rev+":"+k) for k in keys},
                    metallib_sha256=digest,metallib_bytes=size,adapter=sha(probe/"instrument.rs"),
                    binaries={f.name:sha(f) for f in self.audit.iterdir() if f.is_file()},
                    working_bytes=footprint())
        dump(self.record,result)
        print("built",self.rev,digest,flush=True)

    def gates(self,extra):
        import checks
        import run
        run.work=self.audit
        lease()
        p=sp.run([self.audit/"libtests","physics_reference_tests","--ignored","--test-threads=3"],
                 env=dict(os.environ,NB_PHYSICS_REFERENCE="1"),cwd=self.src,check=True,
                 stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
        tests=[l for l in p.stdout.splitlines() if l.startswith("test ")]
        assert any(l.startswith("test result: ok. 9 passed; 0 failed") for l in tests),tests
        (self.outputs/"white.txt").write_text("\n".join(tests)+"\n")
        print("white",tests[-1],flush=True)
        checks.gates(self.name,self.outputs)
        if extra:
            checks.scan(self.name,self.outputs)
            checks.nodes(self.audit/"production",self.outputs)
        lease()

    def cohort(self,key):
        import random10
        runner=random10.runner
        runner.BIN=self.binary
        runner.DATA=random10.cohort_report.DATA=self.work/"batches"
        random10.cohort_report.OUT=self.outputs
        assert runner.RENDERER==self.rev
        assert runner.WORK==self.work
        random10.run(key)
        lease()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    action,ref,*opts=sys.argv[1:]
    v=Run(ref)
    if action=="build": v.build("full" in opts)
    else:
        lease()
        v.valid()
        footprint()
        print("FIFO",os.getppid(),action,v.rev,flush=True)
        if action=="gates": v.gates("full" in opts)
        elif action in ("r5","r6"): v.cohort(action)
        else: raise ValueError(action)
        footprint()
        lease()

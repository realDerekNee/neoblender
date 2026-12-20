"""Build and exercise single-parent R1 ports with the unmodified R2 acceptance harness."""
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import tarfile

from paired import HERE, AUDIT, collect, prepare, run, render_batch, digest
from adapter import specialize
from fixtures_fuzz import check_regressions
from repeat import read

TESTS=HERE.parent/"physics"
MANIFEST=HERE/"r2"/"ports.json"
CODE="crates/neoblender-render"


def git(*args):
    return sp.check_output(["git",*args])


def fixtures(key,table):
    sets=[key] if key!="all" else [k for k in table if k!="all"]
    version=table[key]["commit"]
    if git("show","-s","--format=%P",version).decode().strip()!=table[key]["base"]:
        raise ValueError("not a single-parent port")
    cases={}
    tests=[]
    for item in sets:
        rec=table[item]
        src=json.loads(git("show",version+":"+rec["recipe"]))
        if (src["tests"]!=rec["tests"] or list(src["cases"])!=rec["cases"]
                or src["original"]!=rec["base"] or set(cases).intersection(src["cases"])):
            raise ValueError(item)
        cases.update(src["cases"])
        tests.extend(src["tests"])
    return cases,tests


def name(key):
    return "port"+key.split("-")[0]


def build(key,table):
    sha=table[key]["commit"]
    _,tests=fixtures(key,table)
    # Do not touch the current checkout. Use the release profile with no
    # optimisation only on the render crate. There are no timings in this run.
    path=AUDIT/"port-src"/sha
    path.mkdir(parents=True,exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(git("archive",sha,"crates","Cargo.toml","Cargo.lock","bench/core","bench/scenes/q02_caustics.nb"))) as t:
        t.extractall(path,filter="data")
    src=path/CODE/"src"
    # git archive preserves commit mtimes. Force this render crate to
    # rebuild even when Cargo shares dependency artifacts between ports.
    for file in [src/"lib.rs",src.parent/"build.rs"]:
        file.touch()
    if specialize(src)!="native":
        raise ValueError("port needs a native profile")
    env=dict(os.environ,CARGO_PROFILE_RELEASE_LTO="false",CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
             CARGO_PROFILE_RELEASE_OPT_LEVEL="2",CARGO_TARGET_DIR=str(AUDIT/"target"))
    def cargo(op,*extra):
        cmd=["cargo",op,"--offline","--release","-p","neoblender-render","-j","3",
             "--config","profile.release.package.neoblender-render.opt-level=0",*extra]
        return sp.check_output(cmd,cwd=path,env=env,text=True)
    results=cargo("test","--lib","--",*tests)
    print(results,flush=True)
    if any((f"::{t} ... ok" not in results) for t in tests):
        raise ValueError(f"missing port tests {key}")
    # Same capture as bench/physics/build.py. Keep the full workspace for
    # tests, including the dev-dependencies which the small probe omits.
    target=src/"pathtracer.rs"
    s=target.read_text()
    pos=s.index("let view = opts.view;",s.index("fn finish_render("))
    capture='''if let Ok(path)=std::env::var("PHYS_HDR") {
        let bytes:Vec<u8>=final_hdr.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(path,bytes).unwrap();
    }
    '''
    target.write_text(s[:pos]+capture+s[pos:]+"\n"+(TESTS/"closure.rs").read_text())
    (src/"bin").mkdir(exist_ok=True)
    (src/"bin"/"port_probe.rs").write_bytes((TESTS/"probe.rs").read_bytes())
    (src/"lib.rs").touch()
    manifest=src.parent/"Cargo.toml"
    manifest.write_text(manifest.read_text().replace("[dependencies]","[dependencies]\nserde.workspace = true"))
    cargo("build","--bin","port_probe")
    shutil.copyfile(AUDIT/"target/release/port_probe",AUDIT/name(key))
    (AUDIT/name(key)).chmod(0o755)
    (AUDIT/(name(key)+".sha")).write_text(sha+"\n")
    print(key,sha,digest(AUDIT/name(key)),flush=True)


def stage(keys,table,out,check_only):
    packs=[]
    for key in keys:
        data,_=fixtures(key,table)
        path=out/key
        if check_only:
            if data!=read(path/"recipes.json"):
                raise ValueError(key)
        else:
            prepare(path,data)
        packs.append((key,path,data))
    return packs


def enqueue(packs, batch):
    for key,path,_ in packs:
        run(path,["before",name(key)],batch=batch)


def measure(keys,table,out,check_only):
    packs=stage(keys,table,out,check_only)
    if not check_only:
        with render_batch() as batch:
            enqueue(packs,batch)
    return score(packs, table, check_only)


def score(packs, table, check_only):
    problems=[]
    for key,path,data in packs:
        for b,revision in (("before",table[key]["base"]),(name(key),table[key]["commit"])):
            if read(path/b/"source.json")["commit"]!=revision:
                raise ValueError(b)
            result=collect(path,data,b,save=not check_only,relocated=check_only)
            if check_only and result!=read(path/b/"scores.json"):
                raise ValueError(key)
            for k,v in result.items():
                print(key,b,k,v.get("delta_pct"),v.get("nrmse_pct"),flush=True)
        try:
            check_regressions(result,data)
        except ValueError as e:
            problems.append(str(e))
    if problems:
        raise ValueError(problems)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["build","render","verify"])
    p.add_argument("--out",type=Path,default=AUDIT/"port-pairs")
    p.add_argument("--manifest",type=Path,default=MANIFEST)
    p.add_argument("--only",nargs="+")
    args=p.parse_args()
    table=read(args.manifest)
    keys=args.only or list(table)
    if args.action=="build":
        for k in keys:
            print("building",k,flush=True)
            build(k,table)
    else:
        measure(keys,table,args.out,args.action=="verify")

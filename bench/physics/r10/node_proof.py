"""Record host and shader identities and compare the unchanged instanced backend offline."""
from hashlib import sha256
from pathlib import Path
import re
import subprocess as sp
import sys
from project import ROOT, WORK, SRC, REV, OUT, AUDIT, sha
from compare import read
from certify import dump
from library import measure

C="crates/neoblender-render/"
def source(commit,name):
    return sp.check_output(["git","show",commit+":"+C+"src/"+name],cwd=ROOT)


def expanded(commit,reference):
    # This is the shared prefix only. The instanced-specific suffix is not edited.
    src=source(commit,"huge/base.metal").replace(b"// NB_NODE_LIBRARY",source(commit,"material_nodes.metal"))
    src=src.replace(b"// NB_INSTANCED_LIBRARY",b"")
    opts="#define NB_PROJECT_REGS 64\n#define NB_INSTANCED 1\n#define NB_NODES 1\n#define NB_LAYER_BASE 0u\n"
    opts+="#define NB_RECIPROCAL NB_REF\n#define NB_REF "+str(reference)+"\n"
    file=WORK/"instanced-pp.metal"
    file.write_bytes(opts.encode()+src)
    output=sp.check_output(["xcrun","-sdk","macosx","metal","-E","-P",
        "-fmodules-cache-path="+str(WORK/"metalcache"),str(file)])
    return sha256(b" ".join(output.split())).hexdigest()


def record(name,commit,tests):
    rev=sp.check_output(["git","rev-parse",commit],cwd=ROOT,text=True).strip()
    folder=OUT/name
    folder.mkdir(parents=True,exist_ok=True)
    native=source(rev,"metal_pt.metal")
    code,size,metal=measure(WORK/name,native)
    probe_name="p9256147e26" if rev.startswith("9256147e") else "pc865bccadd"
    _,length,probe=measure(AUDIT/probe_name,native)
    assert (length,probe)==(size,metal)
    graph=source(rev,"huge/base.metal").replace(b"// NB_NODE_LIBRARY",source(rev,"material_nodes.metal"))
    test=WORK/"graph.metal"
    test.write_bytes(b"#define NB_NODES 1\n#define NB_PREPARED_GRAPH 1\n"+graph)
    for ref in [0,1]:
        sp.run(["xcrun","-sdk","macosx","metal","-fsyntax-only","-fmodules-cache-path="+str(WORK/"metalcache"),
                "-DNB_REF="+str(ref),str(test)],check=True,capture_output=True)
    shared=[]
    for ref in [0,1]:
        a,b=expanded(REV,ref),expanded(rev,ref)
        assert a==b
        shared.append(dict(NB_REF=ref,original=a,patch=b))
    controls=[("nodes",11),("fixed-white",9)]
    if name=="v5": controls.append(("routing",1))
    for label,count in controls:
        rows=(WORK/(tests+"-"+label+".log")).read_text().splitlines()
        clean=[r for r in rows if r.startswith("test ")]
        assert any(r.startswith(f"test result: ok. {count} passed; 0 failed") for r in clean)
        (folder/(label+"-tests.txt")).write_text("\n".join(clean)+"\n")
    assert "Finished" in (WORK/(tests+"-huge.log")).read_text()
    if (folder/"nodes.csv").exists(): assert {r["binary"] for r in read(folder/"nodes.csv")}=={code}
    dump(folder/"source.json",dict(revision=rev,production_sha=code,metallib_sha256=metal,metallib_bytes=size,
        same_embedded_as=probe_name,prepared_graph_sha=sha(test),syntax_ref=[0,1],instanced_prefix=shared,
        tests=["material_nodes::tests","physics_reference_tests","cargo check --lib --features huge-scenes"]))
    print(name,rev,code,metal)


if __name__=="__main__":
    record(*sys.argv[1:])

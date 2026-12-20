"""Probe the actual two layer responses of the instanced path with a small literal graph."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess as sp
import sys
import numpy as np
from cover_proof import HUGE, PORT, LATEST, code
from project import WORK, HERE, OUT, sha
from compare import save, js
from certify import dump

BUILDS={"before":HUGE+"^","huge":HUGE,"integrated":LATEST,"candidate":PORT}
KINDS=("surface","projected","ior1","metal","glass","coat","tint","anisotropic")
TABLE=WORK/"layer.f32"
BIN=WORK/"cover-bin"
GRAPH=WORK/"literal.f32"
METAL=["xcrun","-sdk","macosx","metal","-fmodules-cache-path="+str(WORK/"metalcache")]
STATES=("product","reference","masked")


def kernel(name,mode):
    rev=BUILDS[name]
    base=code(rev,"metal_pt.metal" if name in ("before","huge") else "huge/base.metal")
    source=base.replace("// NB_NODE_LIBRARY",code(rev,"material_nodes.metal"))
    inst=code(rev,"huge/instanced.metal")
    helper=inst[inst.index("inline float diffusion_return"):]
    helper=helper[:helper.index("\n}")+2]
    visible=inst[inst.index("inline float4 visible_bsdf"):]
    helper+="\n"+visible[:visible.index("\n}")+2]
    part=inst[inst.index("// The projected exit shares"):]
    part=part[part.index("for(uint k="):part.index("}else{")]
    assert "cl.bssrdf_exit=" in part and "cl.n=1;" in part and "K_DIFFUSE" in part
    probe=(HERE/"cover_probe.metal").read_text().replace("// PROJECTED_EXIT",part.strip())
    source=source.replace("// NB_INSTANCED_LIBRARY",helper+"\n"+probe)
    flags=["NB_INSTANCED 1","NB_NODES 1","NB_PROJECT_REGS 64","NB_REF "+str(int(mode=="reference")),
           "NB_RECIPROCAL NB_REF","NB_LAYER_BASE "+str(TABLE.stat().st_size//4-1024)+"u",
           "NB_WAVE "+str(int(mode=="masked"))]
    if mode=="masked": flags.append("NB_MASKED_LIGHT_PDF .5f")
    return "".join("#define "+x+"\n" for x in flags)+source


def target(name,mode):
    return WORK/("cover-"+name+"-"+mode+".metallib")


def build():
    literal=np.zeros((20,4),dtype="<f4")
    literal[11,1]=1
    literal[12,1]=1
    literal[13:]=np.arange(28).reshape(7,4)
    literal.tofile(GRAPH)
    sp.run(["xcrun","clang","-fobjc-arc","-O2","-framework","Metal","-framework","Foundation",
            str(HERE/"cover_probe.m"),"-o",str(BIN)],check=True)
    hashes={}
    for mode in STATES:
        for name in BUILDS:
            p=target(name,mode)
            src=p.with_suffix(".metal")
            src.write_text(kernel(name,mode))
            pp=sp.check_output(METAL+["-E","-P",str(src)])
            digest=sha256(b" ".join(pp.split())).hexdigest()
            hashes[p.name]=digest
            air=src.with_suffix(".air")
            sp.run(METAL+["-c",str(src),"-o",str(air)],check=True)
            sp.run(["xcrun","-sdk","macosx","metallib",str(air),"-o",str(p)],check=True)
            print(p.name,digest[:10],flush=True)
        assert len({hashes[target(k,mode).name] for k in ["huge","integrated","candidate"]})==1
    dump(WORK/"angle-sources.json",dict(shader=hashes,lut=sha(TABLE),graph=sha(GRAPH),builds=BUILDS))


def run():
    assert int(Path(os.environ["NB_BENCH_LOCK"]).read_text())==os.getppid()
    files=[target(k,m) for k in BUILDS for m in STATES]
    dev=sp.check_output([BIN,TABLE,GRAPH,"640",*files],text=True).strip()
    meta=js(WORK/"angle-sources.json")
    meta["device"]=dev
    meta["results"]={}
    rows=[]
    for m in STATES:
        raw={}
        for k in BUILDS:
            path=Path(str(target(k,m))+".f32")
            raw[k]=np.fromfile(path,"<f4").reshape(8,80,16)
            assert np.isfinite(raw[k]).all()
            meta["results"][path.name]=sha(path)
        a,b=raw["before"],raw["integrated"]
        assert np.array_equal(b,raw["candidate"]) and np.array_equal(b,raw["huge"])
        print(m,"change",np.max(np.abs(a-b),axis=(1,2)).tolist(),flush=True)
        # Strict mode and the six excluded material families must be identical.
        assert np.array_equal(a[2:],b[2:])
        assert np.all(b[0,:,10]==0) and np.all(b[1,:,10]>1)
        assert np.all(b[:2,:,4]>0)
        assert np.allclose(b[:2,:,5],b[:2,:,12],rtol=1.e-5,atol=1.e-6)
        if m=="reference":
            assert np.array_equal(a,b)
        else:
            print("samples",b[:2,:,13].sum(),"max sample errors",b[:2,:,14:].max(axis=(0,1)),flush=True)
            assert np.all(b[:2,:,13]>=3)
            assert np.max(b[:2,:,14:])<1.e-5
            assert np.all(a[:2,:,4]==a[:2,:,5])
            assert np.all(b[:2,:,7]==0)
            assert np.allclose(b[:2,:,5]/b[:2,:,4],b[:2,:,6],rtol=1e-5,atol=1.e-6)
            assert np.all(np.ptp(b[:2,:,6].reshape(-1,5),axis=1)>.001)
        for kind in range(8):
            for i,(x,y) in enumerate(zip(a[kind],b[kind])):
                rows.append(dict(mode=m,material=KINDS[kind],eta=1. if kind==2 else 1.15+.25*(i//20),
                    roughness=.1+.25*((i//5)%4),cosine=(.04,.12,.35,.7,1.)[i%5],
                    before_factor=x[5]/x[4] if x[4] else None,after_factor=y[5]/y[4] if y[4] else None,
                    expected_factor=y[6] if y[4] else None,before_red=x[0],after_red=y[0],
                    pdf_before=x[3],pdf_after=y[3],diffuse_pdf_delta=y[7],exit_ior=y[10],
                    masked_diffuse_red=y[12],samples=int(y[13]),value_error=y[14],pdf_error=y[15]))
    save(OUT/"cover-angles.csv",rows)
    dump(OUT/"cover-angles.json",meta)
    print(dev,len(rows))


if __name__=="__main__":
    if "build" in sys.argv: build()
    else: run()

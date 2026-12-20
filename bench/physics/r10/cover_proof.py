"""Audit the two distinct Metal layer implementations and recompute paired skin statistics."""
from pathlib import Path
import json
import subprocess as sp
import sys
import numpy as np
from project import ROOT, HERE, OUT, WORK, sha, snapshot
from compare import save
from certify import dump

C="crates/neoblender-render/src/"
HUGE="40cff558e618d583fee009076c9658c36b5d22b4"
PORT="9256147e26e8bb8ac96339cf61a170d17d83a148"
ORIGIN="384096c2"
LATEST="2b2a51a33a0e09166e273b58518c9debff8c8eeb"
SRC=WORK/"cover-src"


def git(*args):
    return sp.check_output(["git",*args],cwd=ROOT,text=True).strip()


def code(rev,path):
    return sp.check_output(["git","show",rev+":"+C+path],cwd=ROOT).decode()


def tables():
    snapshot(SRC,PORT)
    src=SRC/C/"huge/instanced.rs"
    src.write_text(src.read_text()+"\n"+(HERE/"cover_lut.rs").read_text())


def identity(latest):
    result={}
    for label,rev in [("before",HUGE+"^"),("huge",HUGE),("import",ORIGIN),("integrated",latest),("candidate",PORT)]:
        base="metal_pt.metal" if label in ("before","huge") else "huge/base.metal"
        files={"base":base,"nodes":"material_nodes.metal","scatter":"huge/instanced.metal",
               "macros":"huge/instanced/pipeline.rs","moments":"huge/instanced/moments.rs"}
        objects={k:git("rev-parse",rev+":"+C+path) for k,path in files.items()}
        result[label]=dict(revision=git("rev-parse",rev),blobs=objects)
        if label in ("before","huge"): continue
        std=code(rev,"metal_pt.metal")
        if label!="import":
            result[label]["ordinary_exit_guard"]="if (use_directional(c) || kind == K_COAT) return 1.f;" in std
            assert "diffuse_cover" not in std
        assert "constant bool FC_FIXED_LOBES=false;" in code(rev,base)
        assert "cl.directional = !NB_REF;" in code(rev,files["nodes"])
        assert "cl.bssrdf_exit=float3(" in code(rev,files["scatter"])
        host=code(rev,files["macros"])
        assert "#define NB_INSTANCED 1" in host and "#define NB_RECIPROCAL NB_REF" in host
        assert "include_str!(\"../base.metal\")" in host
        assert code(HUGE,files["macros"]).replace("../../metal_pt.metal","../base.metal")==host
        for k,v in objects.items():
            if k=="macros": continue
            if label=="candidate" and k in ("base","nodes"): continue
            assert result["huge"]["blobs"][k]==v,(label,k)
    assert result["before"]["blobs"]["base"]!=result["huge"]["blobs"]["base"]
    assert result["before"]["blobs"]["nodes"]!=result["huge"]["blobs"]["nodes"]
    result["inherited_commit"]=sp.run(["git","merge-base","--is-ancestor",HUGE,latest],cwd=ROOT).returncode==0
    dump(OUT/"cover-source.json",result)
    print("identical instanced sources",result["integrated"])


def regions(folder):
    paired=[]
    manifest={}
    for key in ("skin","six-picks"):
        path=folder/(key+".npz")
        header=folder/(key+".json")
        prior=json.loads(header.read_text())
        count=len(prior["seeds"])
        assert count==len(set(prior["seeds"]))>=2
        coeff=(np.ones((count,count))-np.eye(count))/(count*(count-1))
        def cross(a,b):
            return float(((a @ b.T)*coeff).sum())
        with np.load(path,allow_pickle=False) as ar:
            for region,y in (("brow",8),("eye",40),("nose",72)):
                def pair(tag):
                    on,off=[ar[tag+"_"+mode][:,y:y+32,8:40,:].astype(float) for mode in ("on","off")]
                    assert on.shape==off.shape==(count,32,32,3)
                    return (on-off).reshape(count,-1),on[...,0].mean(),off[...,0].mean()
                ref,r_on,r_off=pair("cycles")
                signal=cross(ref,ref)
                for tag,listed in prior["data"].items():
                    x,a,b=pair(tag)
                    sq=cross(x-ref,x-ref)
                    d=dict(gain=cross(x,ref)/signal,signed_error=sq,signal=signal,
                        cross_pct=100*np.sqrt(max(0.,sq/signal)),red=100*(a/r_on-1),off_red=100*(b/r_off-1))
                    for field in d:
                        if field in listed[region] and listed[region][field] is not None:
                            assert abs(d[field]-listed[region][field])<1.e-7,(key,region,tag,field,d[field],listed[region][field])
                    paired.append(dict(group=key,region=region,stage=tag,seeds=count,spp=prior["spp"],**d))
        manifest[key]=dict(data_sha=sha(path),summary_sha=sha(header),seeds=prior["seeds"])
    dump(OUT/"cover-inputs.json",manifest)
    save(OUT/"cover-regions.csv",paired)
    print("paired windows",len(paired))


if __name__=="__main__":
    if sys.argv[1]=="tables": tables()
    else:
        identity(sys.argv[2] if len(sys.argv)>2 else LATEST)
        regions(Path(sys.argv[1]))

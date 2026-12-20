"""Tangent-map boundary controls on the real production loader, including mixed flags."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile
import numpy as np
from PIL import Image

from drive import Run, STAGE, lease, dump, sha
from compare import save


def quad(folder,kind,hard,tinted,ior):
    # Independent version of the geometry in the cloth/normal regressions at eca62697.
    # Use the very same pixels and emitter position in every comparison.
    normal=(-.6,0,.8) if kind=="rear" else (0,0,1)
    mat=dict(base_color=[.11,.36,.86],metallic=0,roughness=.6,ior=ior,normal_tile=0,
             data_normal=True,use_bump_map_correction=not hard)
    if kind=="gloss":
        # Full mix, no Lambertian left. Diffuse smoothing cannot recolor it.
        mat.update(fixed_gloss=[.84,.28,.09,1.],tinted_gloss=tinted)
    if kind=="cloth":
        pixels=np.full((32,32,4),[128,128,255,255],dtype=np.uint8)
        h=abs((np.arange(32)+.5)/32-.5)
        pixels[:,:,3]=np.rint(255*(1.055*h**(1/2.4)-.055))
        Image.fromarray(pixels).save(folder/"map0.png")
        mat.update(base_color=[.018]*3,roughness=.84,height_field=[1,1,4,3],displacement_bump=True)
        del mat["data_normal"]
    else:
        Image.new("RGB",(8,8),(230,128,204)).save(folder/"map0.png")
    with (folder/"geometry.bin").open("wb") as f:
        for u,v in [(0,0),(1,0),(1,1),(0,0),(1,1),(0,1)]:
            f.write(struct.pack("<8f",2*u-1,2*v-1,0,*normal,u,v))
    spec=dict(width=96,height=96,exposure=0,bounces=0,
        limits=dict(bounces=[2,2,2],clamp=[0,0],width=1,blur=0),
        camera=dict(id="cam",position=[0,0,2.5],target=[0,0,0],up=[0,1,0],lens_mm=50,
                    sensor_width_mm=36,dof_fstop=None,dof_focus_dist=2.5),
        shift=[0,0],lights=[dict(id="key",kind=dict(type="point",position=[3,0,1.5],radius=.01),
                                 energy=100,color=[1,1,1])],
        profiles=[dict(axis=[1,0,0],reach=0,smooth=False,mis=False,cast_shadow=True)],
        environment=dict(bg_color=[0,0,0],strength=0),
        materials={"surface":mat},blocks=[["surface",2]])
    dump(folder/"scene.json",spec)


def render(binary,folder):
    env={k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_"))}
    env.update(NB_RENDER_CORE="1",NB_DUMP_AOV=str(folder/"probe"),NB_ADAPTIVE="0",
               NB_CLAMP_INDIRECT="0",NB_FILTER_GLOSSY="0",NB_BENCH_STOP_ON_RESET="1")
    job=dict(out=str(folder),name="normal",height=96,ref=True,probe=True,
             runs=1,spp=8,seed=42,tag="normal",profile="scene")
    lease()
    result=sp.run(["nice","-n","12",binary,json.dumps(job)],env=env,capture_output=True,text=True,cwd=folder)
    if result.returncode or "Metal retry" in result.stderr:
        raise RuntimeError((result.stdout+result.stderr)[-1400:])
    with (folder/"normal-0.aov").open("rb") as f:
        assert struct.unpack("<II",f.read(8))==(96,96)
        rgb=np.fromfile(f,"<f4").reshape(3,96,96,3)[0]
    assert np.isfinite(rgb).all()
    return rgb


def probe(binary,out,label):
    lease()
    results={}
    rows=[]
    src=sha(binary)
    for kind,ior in (("rear",1.),("rear",1.45),("front",1.),("front",1.45),("gloss",1.),("cloth",1.45)):
        for hard in (False,True):
            for tint in ((False,True) if kind=="gloss" else (False,)):
                with tempfile.TemporaryDirectory(dir=STAGE) as td:
                    folder=Path(td)
                    quad(folder,kind,hard,tint,ior)
                    x=render(binary,folder)
                    center=x[36:60,36:60].mean(axis=(0,1),dtype="d")
                    row=dict(kind=kind,ior=ior,hard=hard,tinted=tint,
                             mean=center.mean(),r=center[0],g=center[1],b=center[2],
                             left=x[20:76,10:39].mean(dtype="d"),right=x[20:76,57:86].mean(dtype="d"),
                             digest=hashlib.sha256(x.tobytes()).hexdigest(),
                             spec_sha=sha(folder/"scene.json"),binary=src)
                    rows.append(row)
                    results[kind,ior,hard,tint]=row
    out.mkdir(exist_ok=True,parents=True)
    save(out/"boundary.csv",rows)
    def pair(kind,ior=1.,tinted=False,col="mean"):
        return [results[kind,ior,hard,tinted][col] for hard in (False,True)]
    equal=lambda v:v[0]==v[1]
    back=pair("rear")+pair("rear",1.45)
    front=pair("front")
    front_spec=pair("front",1.45)
    mask=pair("cloth",1.45,col="right")
    lit=pair("cloth",1.45,col="left")
    fixed=pair("gloss",col="digest")
    tinted=pair("gloss",tinted=True,col="digest")
    tests=dict(rear_dark=max(map(abs,back))<1e-7,
               diffuse_boundary=1e-3<front[0]<front[1],
               dielectric_boundary=1e-3<front_spec[0]<front_spec[1],
               height_dark=max(map(abs,mask))<1e-7 and min(lit)>1e-3,
               height_unchanged=equal(pair("cloth",1.45,col="digest")),
               fixed_independent=equal(fixed),tinted_independent=equal(tinted),
               tint_effective=all(x!=y for x,y in zip(fixed,tinted)))
    data=dict(label=label,binary=src,tests={k:bool(v) for k,v in tests.items()},rear=back,diffuse=front,dielectric=front_spec,cloth_dark=mask,cloth_lit=lit)
    dump(out/"boundary.json",data)
    print(label,tests,front,back,flush=True)
    lease()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    lease()
    run=Run(sys.argv[1])
    run.valid()
    probe(run.audit/"production",run.outputs,run.rev)

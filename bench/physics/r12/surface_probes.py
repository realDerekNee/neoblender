"""Bound the mapped-normal, lamp and nested-blue errors with controlled Studio fixtures."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image

from freeze import FROZEN,PROD,Run,INPUT,WORK,PREV,D,lease,sha,dump,footprint
from normal import probe
from compare import read,js


def nested_blue(which):
    # Match production R30's two-grid fixture; run each snapshot's real staging code.
    file=INPUT/which/"bench/production/height_fields.py"
    spec=importlib.util.spec_from_file_location("fields_"+which,file)
    fields=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fields)
    def texture(values,color_space):
        h,w=values.shape
        pixels=np.ones((h,w,4),np.float32)
        pixels[:,:,:3]=values[:,:,None]/255
        return SimpleNamespace(source="FILE",depth=24,is_float=False,size=(w,h),
            colorspace_settings=SimpleNamespace(name=color_space),
            pixels=SimpleNamespace(foreach_get=lambda x:np.copyto(x,pixels.ravel())))
    def sample(image,u,v):
        ny,nx=image.shape
        x,y=u*nx-.5,v*ny-.5
        ix,iy=np.floor(x).astype(int),np.floor(y).astype(int)
        fx,fy=x-ix,y-iy
        return sum(image[(iy+j)%ny,(ix+i)%nx]*wx*wy for i,wx in [(0,1-fx),(1,fx)]
                   for j,wy in [(0,1-fy),(1,fy)])
    y,x=np.indices((11,17))
    blue=(3*x+2*y)%5*60+7
    base=texture(np.full((3,4),96),"Non-Color")
    detail=texture(blue,"sRGB")
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        out=Path(tmp)
        pending={}
        opts={"pending_blue":pending} if hasattr(fields,"resolve_blue") else {}
        param=fields.stage(out,4,([.12,1,1,1],base,detail,base),**opts)
        rec=dict(normal_tile=4,height_field=param,base_tile=0,encoded_base=True)
        if pending: fields.resolve_blue(out,rec,pending[4],detail)
        fields.finish(out,{"sample":rec})
        grid=np.array(Image.open(out/"map4.png")).view(">u2").astype(float)/65535
    v,u=np.mgrid[.1:.9:57j,.1:.9:91j]
    def error(t):
        b=sample(blue[::-1]/255,t,v)
        linear=np.where(b<=.04045,b/12.92,((b+.055)/1.055)**2.4)
        target=.5*(96/255+linear)
        value=sample(grid[...,0],t,v)
        if param[3]==5: value=.5*(value+linear)
        return value-target
    e=error(u)
    slope=error(u+1/160)-e
    return dict(source=sha(file),mode=param[3],samples=u.size,du=1/160,
                height_rms=float(np.sqrt(np.mean(e*e))),slope_rms=float(np.sqrt(np.mean(slope*slope))),
                displacement_max=float(np.max(abs(grid[...,1]-96/255))))


def launch(args,worker_nice):
    lease()
    p=sp.run(["nice","-n",str(worker_nice),*args],text=True,capture_output=True)
    if p.returncode or "Metal retry" in p.stderr: raise RuntimeError(p.stderr[-600:])
    meta,=[json.loads(s[7:]) for s in p.stdout.splitlines() if s.startswith("RESULT ")]
    assert meta["device"]=="metal"
    return p.returncode


def shapes(exe):
    # The follow-up supplies the test, never a replacement for the measured executable.
    sys.path.insert(0,str(INPUT/"next/bench/production"))
    import normal_boundary_probe,lamp_shape_probe
    prior=os.environ.copy()
    data={"binary":sha(exe)}
    try:
        for name,test in (("normal",normal_boundary_probe),("lamp",lamp_shape_probe)):
            with tempfile.TemporaryDirectory(dir=WORK) as tmp:
                d=Path(tmp)/name
                status=test.run(d,exe,launch)
                data[name]=js(d/"results.json")
                data[name+"_test_status"]=status
    finally:
        os.environ.clear()
        os.environ.update(prior)
    return data


def run():
    lease()
    footprint()
    v=Run(FROZEN)
    v.valid()
    stock=v.audit/"production"
    controls=PREV/"measurements"/PROD[:12]
    future=js(controls/"independent-probes.json")
    assert future["binary"]==js(controls/"build.json")["binaries"]["production"]
    old=shapes(stock)
    dump(D/"lamps.json",dict(frozen=old,candidate=future))
    probe(stock,D,v.rev)
    baseline=js(D/"boundary.json")
    after=js(controls/"boundary.json")
    for a,b in zip(read(D/"boundary.csv"),read(controls/"boundary.csv"),strict=True):
        assert a["spec_sha"]==b["spec_sha"]
    dump(D/"normals.json",dict(frozen=baseline,candidate=after))
    assert not baseline["tests"]["rear_dark"] and all(after["tests"].values())
    assert old["lamp"]["rectangle"]["passed"] and all(r["passed"] for r in future["lamp"].values())
    for shape in ["disk","ellipse"]:
        assert not old["lamp"][shape]["passed"]
    checks={k:nested_blue(k) for k in ("stock","next")}
    dump(D/"blue.json",checks)
    assert checks["stock"]["slope_rms"]>.02 and checks["next"]["slope_rms"]<1.e-6
    print(checks)
    lease()
    footprint()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    run()

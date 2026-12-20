"""A uniform half-space separates reflected and transmitted flux at one rough interface."""
import argparse
import itertools
import json
from pathlib import Path
import math

from paired import prepare, run, collect
from recheck import controls
from scenes import scene, plane, convert, mat
from fixtures_fuzz import check_regressions


def cases():
    items={}
    for eta, rough, mu in itertools.product([1.17,1.5,2.0],[.78,.94],[.25,.71,1.]):
        for side in ("front","back"):
            v=controls()["glass_"+side]
            v["objects"]["hero"]["material"].update(roughness=rough,ior=eta)
            # The camera remains below the upper mask and always points
            # towards the centre of the plane. At grazing incidence keep the
            # whole image on the same side of the horizon.
            v["camera"].update(position=[2*math.sqrt(1.-mu**2),0.,2*mu],lens_mm=160.)
            key=f"{side}_{round(100*eta)}_{round(100*rough)}_{round(100*mu)}"
            items[key]=dict(v,w=16,h=16,spp=4096)
    for w in [0.,.5,1.]:
        for rough in [0.,.24]:
            # Black diffuse substrate isolates the two dielectric interfaces.
            m=mat(0.,ior=2.,roughness=rough,clearcoat=w,clearcoat_roughness=.2)
            ob=dict(hero=dict(plane(0,m,-50,50,-50,50),node="coat"))
            v=convert(scene(ob,[],env=1.),"meters")
            items[f"coat_{round(100*w)}_{round(100*rough)}"]=dict(
                v,index=-1,family="coat",w=24,h=24,spp=2048)
    for kind in ("glass","principled"):
        m=mat(1. if kind=="glass" else .5,ior=1.5,roughness=0.,transmission=float(kind=="glass"))
        ob=dict(hero=dict(plane(0,m,-50,50,-50,50),node=kind))
        lamp=dict(id="pin",kind=dict(type="point",position=[0.,0.,2.],radius=0.),energy=30.,color=[1.]*3)
        # A singular point source does not illuminate the smooth interface
        # via continuous next-event estimation. Leave nonzero diffuse/world.
        v=convert(scene(ob,[lamp],env=.2,lens=400.),"meters")
        items["smooth_"+kind]=dict(v,index=-1,family="delta",w=24,h=24,spp=2048)
    return json.loads(json.dumps(items))


def check(path,binaries,verify):
    recipes=cases()
    if verify:
        if json.loads((path/"recipes.json").read_text())!=recipes:
            raise ValueError("changed interfaces")
    else:
        prepare(path,recipes)
        run(path,binaries)
    for b in binaries:
        scores=collect(path,recipes,b,save=not verify,relocated=verify)
        if verify and scores!=json.loads((path/b/"scores.json").read_text()):
            raise ValueError(b)
        for k,r in scores.items():
            print(b,k,round(r["delta_pct"],4),round(r["nrmse_pct"],4),flush=True)
    return scores


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--probes",nargs="+",required=True)
    p.add_argument("--check",action="store_true")
    p.add_argument("--enforce",action="store_true")
    args=p.parse_args()
    scores=check(args.path,args.probes,args.check)
    if args.enforce:
        check_regressions(scores,cases())

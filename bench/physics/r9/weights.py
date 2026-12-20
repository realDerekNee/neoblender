"""Recompute the sampled disk integral and transparent path factors without modifying the film."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from spots import ROOT,WORK,OUT,SCENE,unit,SPP,AOV,RAW,read,write

def integral(check,idx,width,seed):
    """Freeze the recorded point and assume unoccluded disk directions.

    Integrate in GGX half-vector space instead of sampling the lamp. This
    probes sensitivity to the alpha floor locally, not full-scene visibility.
    """
    b=np.array(check["captured"])
    n=unit(b[idx,:3])
    wi=unit(b[1,:3])
    up=unit(np.cross(n,[1.,0.,0.]))
    left=np.cross(up,n)
    x,y=qmc.Sobol(2,scramble=True,seed=seed).random_base2(18).T
    phi=2*np.pi*y
    slope=width*np.sqrt(x/(1.-x))
    ch=1./np.hypot(1.,slope)
    h=ch[:,None]*n+(slope*ch)[:,None]*(np.cos(phi)[:,None]*up+np.sin(phi)[:,None]*left)
    chi=h@wi
    wo=2*chi[:,None]*h-wi
    ci,co=n@wi,wo@n
    light=SCENE["lights"][0]["kind"]
    center=np.array(light["position"])
    axis=unit(center-b[3,:3])
    distance=np.linalg.norm(center-b[3,:3])/(wo@axis)
    point=b[3,:3]+distance[:,None]*wo
    hit=(chi>0)&(co>0)&(wo@b[4,:3]>0)&(distance>0)&(np.linalg.norm(point-center,axis=1)<=check["radius"])
    c=np.cos(np.deg2rad(light["spot_deg"])*.5)
    factor=np.clip((-wo@unit(np.array(light["target"])-center)-c)/((1-c)*light["blend"]),0,1)
    le=check["radiance_b"]*factor**2*(3-2*factor)
    loss=SCENE["environment"]["volume_scatter"]
    tr=np.exp(-loss["density"]*loss["color"][2]*np.maximum(distance,0))
    def lam(mu):
        return (np.sqrt(1+width**2*(1-np.minimum(mu**2,1))/np.maximum(mu**2,1e-12))-1)/2
    assert b[idx+2,3]==2
    tint=b[idx+2,2]
    F=tint+(1-tint)*(1-chi)**5
    v=check["throughput_b"]*le*tr*b[idx+1,2]*F*chi/(ch*ci*(1+lam(ci)+lam(co)))
    return float(np.where(hit,v,0.).mean())


def area():
    raw=np.fromfile(WORK/"panes.bin","<f4").reshape(2,-1,4)
    image=read(RAW/"panes-0.aov")
    old=read(AOV/"e8192-0.aov")
    np.testing.assert_allclose(image[15,67],old[15,67],rtol=1e-5,atol=1e-5)
    records=raw[1,24640:]
    events=records[1:1+2*int(records[0,0])].reshape(-1,2,4).astype(float)
    # Isolate the branch behind two deterministic transparent splits.
    start,=[i for i,(e,d) in enumerate(events) if e[0]==4070 and e[2]==2 and e[3]==0]
    end,=[i for i,(e,d) in enumerate(events) if e[0]==4061 and d[3]>20000]
    rows=[]
    probability=1.
    factor=1.
    for i in range(start,end+1):
        e,d=events[i]
        r=dict(step=i,site=int(e[0]),blue_throughput=e[1],transparent_depth=int(e[2]),
               bounce=int(e[3]),event="",p="",weight_ratio="",args=" ".join(map(str,d)))
        if e[0]==4652 or e[0]==4663:
            passed=e[0]==4652
            p=d[1] if passed else 1.-d[3]
            ratio=e[1]/events[i-1,0,1]
            np.testing.assert_allclose(ratio,d[0]/d[1],rtol=1e-6)
            r.update(event="null" if passed else "surface",p=p,weight_ratio=ratio)
            probability*=p
            factor*=ratio
        elif e[0]==4061:
            r.update(event="emitter")
        elif e[0]==4070:
            r.update(event="roulette")
        elif e[0]==4129:
            r.update(event="medium")
        rows.append(r)
    write(OUT/"area-path.csv",rows)
    assert sum(r["event"]=="null" for r in rows)==8
    assert sum(r["event"]=="surface" for r in rows)==1
    assert probability==2.**-9
    lamp=SCENE["lights"][3]
    assert lamp["kind"]["type"]=="area"
    radiance=lamp["energy"]*lamp["color"][2]/(np.pi*np.prod(lamp["kind"]["size"]))
    i=4985
    a=np.delete(raw,15*228+67,axis=1)[:,:3*SPP].reshape(2,3,SPP,4)[:,:,i].astype(float)
    bsdf=a[0,1,3]
    pdf=a[1,1,0]/len(SCENE["lights"])
    mis=bsdf**2/(bsdf**2+pdf**2)
    np.testing.assert_allclose([mis,pdf],a[0,2,:2],rtol=1e-5)
    fog=SCENE["environment"]["volume_scatter"]
    tr=np.exp(-fog["density"]*fog["color"][2]*a[1,1,2])
    amount=radiance*tr*mis*a[0,1,2]
    np.testing.assert_allclose(amount,a[1,0,0],rtol=1e-5)
    return dict(x=67,y=15,seed=117,index=i,source=lamp["id"],event_blue=a[1,0,0],
                throughput=a[0,1,2],radiance=radiance,transmittance=tr,bsdf_pdf=bsdf,light_pdf=pdf,
                mis=mis,recalculated=amount,initial_branch_mass=a[0,1,1],
                discrete_conditional_probability=probability,probability_reciprocal=1/probability,
                actual_factor=factor,weighted_factor=probability*factor,
                full_sample_b=a[0,0,2],pixel_b=image[15,67,2])


if __name__=="__main__":
    a=area()
    spot=json.loads((OUT/"spot.json").read_text())[0]
    val={}
    for key in ("alpha_input","alpha"):
        samples=[integral(spot,7,spot["lobes"][0][key],s) for s in (21,47,111,438)]
        val[key]=dict(runs=samples,mean=np.mean(samples))
    val["sensitivity_pct"]=100*(val["alpha"]["mean"]/val["alpha_input"]["mean"]-1)
    print("area",a["recalculated"],a["weighted_factor"])
    print("floor",val)
    (OUT/"weights.json").write_text(json.dumps(dict(area=a,local_ggx=val),indent=2)+"\n")

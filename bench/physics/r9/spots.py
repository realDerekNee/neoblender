"""Explain R8 d110 seed-local peaks. Never use the counterfactuals for gating."""
from pathlib import Path
import json
import csv
import math
import numpy as np

from prepare import ROOT, WORK, sha
from trace import AOV, PIXELS, SPP
from cohort_report import OUT,write

FILES={117:"e8192-0",158:"e8192-1",199:"extra8192-0",240:"extra8192-1"}
SCENE=json.loads((AOV/"scene.json").read_text())
PROOF=json.loads((ROOT/"bench/physics/r8/measurements/convergence.json").read_text())
RAW=WORK/"pixel/actual-rr-hair"


def read(p):
    image=p.suffix==".aov"
    if p.name in PROOF:
        assert sha(p)==PROOF[p.name]
    return np.fromfile(p,"<f4",offset=8 if image else 0,count=128*228*3).reshape(128,228,3).astype(float)


def unit(a):
    return a/np.linalg.norm(a)


def panel():
    records=[]
    table={}
    for s,f in FILES.items():
        source=read(AOV/(f+".aov"))
        replay=read(RAW/f"sample{s}-0.aov")
        buf=np.fromfile(WORK/f"sample{s}.bin","<f4").reshape(2,-1,4).astype(float)
        for j,(x,y) in enumerate(PIXELS):
            a,b=buf[:,j*64:j*64+64]
            sample,event,raw,light,terms,segment=a[:6]
            rgb=source[y,x]
            np.testing.assert_allclose(replay[y,x],rgb,rtol=1e-5,atol=1e-5)
            lamp,check="",None
            if int(event[1])==4061:
                lamp=SCENE["lights"][int(light[3])]["id"]
                if int(light[3])==3:
                    spec=SCENE["lights"][3]
                    fog=SCENE["environment"]["volume_scatter"]
                    L=spec["energy"]*spec["color"][2]/(np.pi*np.prod(spec["kind"]["size"]))
                    attenuation=np.exp(-fog["density"]*fog["color"][2]*light[2])
                    mis=raw[3]**2/(raw[3]**2+(light[0]/len(SCENE["lights"]))**2)
                    check=L*attenuation*mis*raw[2]
                    np.testing.assert_allclose(check,event[0],rtol=1e-5)
            elif int(event[1])==4642 and int(b[0,2])==int(sample[3]) and b[0,0]>0:
                lamp=SCENE["lights"][int(b[0,3])]["id"]
            records.append(dict(seed=s,x=x,y=y,lamp=lamp,area_check=check,r=rgb[0],g=rgb[1],b=rgb[2],
                                replay_max_abs=max(abs(replay[y,x]-rgb)),
                                sample_index=int(sample[3]),sample_b=sample[2],
                                sample_share_pct=100*sample[2]/(SPP*rgb[2]),
                                event_b=event[0],source_line=int(event[1]),bounce=int(event[2]),
                                weight=event[3],before_weight_b=raw[0],branch_mass=raw[1],
                                throughput_b=raw[2],bsdf_pdf=raw[3],
                                light_pdf=light[0],light_b=light[1],distance=light[2],
                                without_peak_sample_b=(SPP*rgb[2]-sample[2])/(SPP-1)))
            table[(s,x,y)]=a,b
    write(OUT/"peaks.csv",records)
    return table


def ggx(a,b,wi,wo,idx):
    # Independent evaluation in float64. Compare to the float32 shader
    # including its finite near-specular width on both sampling and evaluation.
    n=unit(b[idx,:3])
    alpha=max(1e-4,b[idx,3])
    eta=b[idx+1,3]
    lobe=int(b[idx+2,3])
    h=unit(wi+wo)
    ci,co,chi=n@wi,n@wo,h@wi
    s2=np.linalg.norm(np.cross(n,h))**2
    assert min(ci,co,chi)>0 and lobe in (1,2,3)
    assert not b[idx+4].any() and b[idx+6,0]==0
    D=alpha**2/(np.pi*(s2+alpha**2*(h@n)**2)**2)
    def lam(v):
        return (math.sqrt(1+alpha**2*(1-v*v)/(v*v))-1)/2
    if lobe==2:
        tint=b[idx+2,2]
        F=tint+(1-tint)*(1-chi)**5
    else:
        assert b[idx+5,2]==1
        ct=math.sqrt(1-(1-chi**2)/eta**2)
        F=(((chi-eta*ct)/(chi+eta*ct))**2+((eta*chi-ct)/(eta*chi+ct))**2)/2
    value=b[idx+1,2]*F*D/(4*ci*(1+lam(ci)+lam(co)))
    return dict(kind=lobe,alpha_input=b[idx,3],alpha=alpha,cos_i=ci,cos_o=co,
                half_angle_rad=math.asin(math.sqrt(s2)),D=D,F=F,blue_f64=value,blue_metal=b[idx+3,2])


def spot(seed,x,y,data):
    a,b=data
    assert int(a[1,1])==4642 and a[1,2]==0 and a[0,3]==b[0,2]
    assert b[0,3]==0 and b[2,3]==0 and b[5,2]==1
    assert SCENE["cycles"]["sample_clamp_direct"]==0
    light=SCENE["lights"][0]
    radius=SCENE["profiles"][0]["spot_radius"]
    wi,wo=unit(b[1,:3]),unit(b[2,:3])
    p=b[3,:3]
    center=np.array(light["kind"]["position"])
    axis=unit(center-p)
    t=(axis@(center-p))/(axis@wo)
    offset=np.linalg.norm(p+t*wo-center)
    assert offset<radius and abs(t-b[5,3])<1e-4
    # Disk area to solid angle. The cone attenuation for both samples is 1.
    pdf=b[5,0]*t*t/(np.pi*radius**2*(axis@wo))
    radiance=light["energy"]*light["color"][2]/(4*np.pi**2*radius**2)
    assert abs(pdf/b[6,3]-1)<1e-5 and abs(radiance/b[6,2]-1)<1e-5
    lobes=[]
    for j in range(int(b[1,3])):
        idx=7+j*7
        if b[idx+2,3] in (1,2,3):
            lobes.append(ggx(a,b,wi,wo,idx))
    fe=sum(q["blue_f64"] for q in lobes)
    # Exclude the tiny diffuse or sheen term from the independent estimate.
    # The full estimator check below puts it back using the recorded BSDF.
    tp=a[2,2]
    transmittance=a[4,3]
    assert a[4,1]==1 and a[4,2]==1 and a[2,1]==1
    f64=fe*tp*transmittance*radiance/pdf
    exact=b[0,0]*tp*transmittance*radiance/pdf
    primary=max(lobes,key=lambda v:v["blue_f64"])
    # First-order angular measure, conditional on this exact surface point.
    # d(omega_o) = 4 (wi . h) d(omega_h); not a per-pixel occurrence rate.
    cone=4*np.pi*primary["cos_i"]*math.sin(primary["half_angle_rad"])**2
    err=100*(f64/a[1,0]-1)
    assert abs(err)<0.5 and abs(exact/a[1,0]-1)<1e-5
    return dict(seed=seed,x=x,y=y,zero_based_sample=int(b[0,2]),lamp=light["id"],
                tri=int(b[3,3]),mat=int(b[4,3]),selection=b[5,0],correction=b[5,1],offset=offset,
                radius=radius,radiance_b=radiance,pdf=pdf,mis_weight=b[5,2],
                throughput_b=tp,transmittance=transmittance,contribution_b=a[1,0],
                recalculated_b=exact,ggx_only_b=f64,ggx_error_pct=err,
                conditional_cone_mass=cone*pdf,main_fraction=primary["blue_metal"]/b[0,0],
                lobes=lobes,captured=b[:7+7*int(b[1,3])].tolist())


def cycles():
    rows=[]
    for seed in (42,83,124,165):
        folder=ROOT/("target/r8/ref8192" if seed<100 else "target/r8/ref8192x")/"base"
        layers={p.name.split(".")[2]:read(p) for p in folder.glob(f"{seed}.exr.*.f32")}
        for x,y in PIXELS:
            def mean(k):
                color=k.split()[0]+" Color"
                return float(np.mean((layers[k]*layers.get(color,1))[y,x]))
            combined=mean("Combined")
            parts={k:mean(k) for k in layers if k!="Combined" and not k.endswith(" Color")}
            rows.append(dict(seed=seed,x=x,y=y,combined=combined,**parts,residual=combined-sum(parts.values())))
    write(OUT/"cycles-pixels.csv",rows)


if __name__=="__main__":
    table=panel()
    checks=[spot(*k,table[k]) for k in [(117,174,104),(240,116,12)]]
    for row in checks:
        print(row["seed"],row["ggx_only_b"],row["contribution_b"],row["ggx_error_pct"],row["conditional_cone_mass"])
    (OUT/"spot.json").write_text(json.dumps(checks,indent=2)+"\n")
    cycles()

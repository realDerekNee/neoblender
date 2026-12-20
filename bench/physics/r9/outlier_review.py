"""Independently check archived seed means and single-event radiance estimates."""
from pathlib import Path
import csv
import math
import numpy as np
from prepare import draw

OUT=Path(__file__).resolve().parent/"measurements"


def rows(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def write(name,values):
    with (OUT/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=values[0],lineterminator="\n")
        w.writeheader()
        w.writerows(values)


def review():
    records={r["case"]:r for r in rows("corrected/r6.csv") if r["spp"]=="1024"
             and (int(r["neo_isolated"]) or int(r["cycles_isolated"]))}
    assert len(records)==8
    replay=rows("outlier-replay.csv")
    seeds=rows("outlier-seeds.csv")
    peaks=rows("outlier-peaks.csv")
    prefix=rows("outlier-prefix.csv")
    assert len(replay)==2*len(records) and len(seeds)==34*len(replay)
    assert len(peaks)==sum(int(r["neo_isolated"])+int(r["cycles_isolated"]) for r in records.values())
    assert len(prefix)==len([r for r in peaks if r["engine"]=="metal"])
    assert all(float(r["replay_error"])==0 and r["monotonic"]=="True" for r in prefix)
    summary=[]
    for r in replay:
        k,mode=r["case"],r["engine"]
        field="neo" if mode=="metal" else "cycles"
        values=[x for x in seeds if x["case"]==k and x["engine"]==mode]
        pair=[x for x in values if x["original"]=="1"]
        fresh=[x for x in values if x["original"]=="0"]
        assert {int(x["seed"]) for x in pair}=={233,9941}
        assert {int(x["seed"]) for x in fresh}=={70001+1009*i for i in range(32)}
        original=float(records[k][field])
        mean=sum(float(x["mean"]) for x in pair)/2
        exact=records[k][field+"_digest"]==r["digest"]
        assert exact==(r["matches"]=="True")
        summary.append(dict(case=k,engine=mode,archive=original,replay=mean,
                         relative_pct=100*(mean/original-1),exact_buffers=exact,
                         isolated_seeds_of_32=sum(int(v["isolated"])>0 for v in fresh),
                         isolated_pixels=sum(int(v["isolated"]) for v in fresh)))
    write("outlier-means.csv",summary)
    # Do not infer equality of buffers from agreement of means.
    print("Exact",sum(v["exact_buffers"] for v in summary),"/",len(summary),
          "different",[(v["case"],v["engine"],v["relative_pct"]) for v in summary if not v["exact_buffers"]])
    data=draw()
    tests=[]
    for k in ("r5857","r884"):
        case=data[k]
        row,=[r for r in prefix if r["case"]==k]
        assert int(row["strata"])==1
        unit=float(case["metres"])
        light=case["lights"][0]
        assert light["kind"]["type"]=="area" and light["id"]=="L0"
        w,h=light["kind"]["size"]
        floor=case["objects"]["floor"]["material"]
        assert floor["ior"]==1 and floor["metallic"]==0 and floor["transmission"]==0
        # Blender multiplies the linear dimensions by the scene unit length
        # and its emission power by unit squared. Both units cancel in Le.
        le=light["energy"]*unit**2*np.array(light["color"])/(math.pi*(w*unit)*(h*unit))
        expected=le*np.array(floor["base_color"])
        value=np.array([float(row[channel]) for channel in "RGB"])
        factor=2*float(row["L0"])/float(row["mean"])
        for i,channel in enumerate("RGB"):
            tests.append(dict(case=k,channel=channel,size_m=w*unit,radiance=le[i],
                         floor_reflectance=floor["base_color"][i],predicted=expected[i],
                         observed=value[i],error_pct=100*(value[i]/expected[i]-1),
                         twice_half_light_over_original=factor))
        assert max(abs(value/expected-1))<2e-5 and abs(factor-1)<.001
        print(k,"max RGB relative error %",100*max(abs(value/expected-1)),
              "mean contribution",value.mean()/(16*16*1024*2))
    write("outlier-radiance.csv",tests)


if __name__=="__main__":
    review()

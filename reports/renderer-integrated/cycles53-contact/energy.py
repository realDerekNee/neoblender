"""Compare raw whole-image means only when the scene does not composite its output."""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import numpy as np

# R3 report, five-scene table (rounded to seven decimals).
RAW = {"monster":(.0905394,.0897446), "classroom":(.2273354,.2240513)}
# R6 ABBA retest (rounded to six decimals), no camera experiment.
RETEST = {"monster":(.090469,.090483), "classroom":(.226082,.226606)}


def compare(p):
    meta=json.loads((p.refs/"index.json").read_text())
    with (p.out/"linear-means.csv").open("w",newline="") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow(["scene","line","source","before","after","target52","target53","abs_bias52_before_pp",
                      "abs_bias52_after_pp","abs_bias53_before_pp","abs_bias53_after_pp","delta52_pp","delta53_pp",
                      "ref53_A","ref53_B","note"])
        for scene,(old,start) in RAW.items():
            note=meta[scene]["checks"]
            samples=sum(step[3] for step in note["samples"])
            with np.load(p.refs/(scene+".npz"),allow_pickle=False) as npz:
                a,b=(npz[key].T.copy().view("<f8").ravel() * 2 / samples for key in "ab")
            ref=(a+b)*.5
            assert hashlib.sha256(ref.astype("<f4").tobytes()).hexdigest()==note["sha256"]
            new=float(ref.mean())

            def add(r,commit,x,y,kind):
                b0,b1,c0,c1=[abs(100*(u/target-1)) for target in (old,new) for u in (x,y)]
                out.writerow([scene,r,commit,x,y,old,new,b0,b1,c0,c1,b1-b0,c1-c0,a.mean(),b.mean(),kind])
                if max(abs(c1-c0),abs(b1-b0))>1e-5:
                    print(scene,commit,*(round(v,6) for v in (b1-b0,c1-c0)))
            stage=start
            for r in (3,4):
                with (p.context/f"denoise-parity-r{r}"/"changes.csv").open() as h:
                    for row in csv.DictReader(h):
                        if row["scene"]!=scene or row.get("region","all")!="all":
                            continue
                        if r==3:
                            x=stage
                            y=x+float(row["delta_mean"])
                            stage=y
                        else:
                            x,y=(old*(1+float(row[j+"_bias"])/100) for j in ("before","after"))
                            if row["step"]=="1":
                                assert abs(x-stage)<2e-7
                        add(r,row["commit"],x,y,"recovered mean, not a pixel metric")
            add(5,"e6de64b8..4f2dda9a",y,RETEST[scene][0],"endpoints from different captures, aggregate only")
            add(6,"8670e93a+2cc6fd14",*RETEST[scene],"paired group, old target held fixed")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for k in ("refs","out","context"):
        ap.add_argument("--"+k,type=Path,required=True)
    compare(ap.parse_args())

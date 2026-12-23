"""Audit a change in scene transport separately from the fixed pre-port timings."""
import json
import re
from pathlib import Path

import numpy as np
from round_seven import root, prod, out, read, csvfile, criteria, focus_widths, load, TOL, data
from r7_scene import replay_settings


def furnace():
    work = Path("target/caustics-r7")
    records = []
    for log in ["white","glass","film","r7"]:
        lines = (work/(log+".log")).read_text()
        assert "test result: ok." in lines and " 0 failed;" in lines
        (root/(log+".log")).write_text(lines)
    text = (root/"white.log").read_text()
    for row in re.findall(r"glass r=(\S+) eta=(\S+) mu=(\S+) R=(\S+) T=(\S+)", text):
        rough,ior,mu,r,t = map(float,row)
        records.append(dict(roughness=rough,ior=ior,cosine=mu,reflection=r,transmission=t,
                            total=round(r+t,6),error_pct=round(100*(r+t-1),5)))
    assert len(records)==18 and all(abs(r["error_pct"])<=1. for r in records)
    csvfile(root/"white.csv",records)


def changes():
    rows = [r for r in read(root/"comparisons.csv") if r["control"].startswith("tier")]
    index = {(r["scene"],r["w"],r["tag"]):r for r in rows}
    edges, pairs = [], []
    for r in rows:
        if "-r7scene-" not in r["tag"]:
            continue
        name,w,tag = r["scene"],r["w"],r["tag"]
        receipt, = json.loads((data/w/name/tag/"results.json").read_text())
        assert receipt["flags"]["NB_BENCH_CYCLES"]==replay_settings(name)
        before = next((index[(name,w,k)] for ver in ("r7delta","r6slice","r6native")
                       if (name,w,(k:=tag.replace("r7scene",ver))) in index),None)
        count = peak = ""
        if name=="water" and w=="1920":
            ref=focus_widths(load(prod/"1920/water/cycles/probmean.png"))
            new=focus_widths(load(out/r["png"])[810:,1215:1305])
            delta=[new[k]["edge10_90"]-ref[k]["edge10_90"] for k in ref]
            count=sum(abs(d)<=TOL for d in delta)
            peak=round(max(map(abs,delta)),6)
            for (x,side),d in zip(ref,delta):
                edges.append(dict(tag=tag,x=x,side=side,delta_px=d,ok=int(abs(d)<=TOL)))
        if before:
            a,b=load(out/before["png"]),load(out/r["png"])
            err=np.abs(a-b)*255.
        pairs.append(dict(scene=name,w=w,tag=tag,prior_tag=before["tag"] if before else "",
                          before_ms=before["first_ms"] if before else "",after_ms=r["first_ms"],
                          same_png=int(before["png_sha"]==r["png_sha"]) if before else "",
                          mean_abs_code=round(float(np.mean(err)),6) if before else "",
                          **{"change_"+m: round(float(r[m])-float(before[m]),7) if before else "" for m in criteria},
                          **{"vs_cy_"+m:round(float(r[m]),7) for m in criteria},
                          edge_ok=count,max_delta_px=peak,misses=r["misses"],
                          matched_x=r["matched_x"] if count in ("",18) else ""))
    csvfile(root/"port-check.csv",pairs)
    csvfile(root/"port-edges.csv",edges)
    for r in pairs:
        print(r["scene"],r["w"],r["tag"],r["misses"],r["edge_ok"],r["matched_x"])


if __name__=="__main__":
    furnace()
    changes()

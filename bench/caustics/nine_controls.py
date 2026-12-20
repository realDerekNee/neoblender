"""Recheck every completed control pair and summarize matched frame times."""
import json
import sys
from statistics import median

from PIL import Image
from glass_proof import leases
from glass_round import read, csvfile, sha, out
from nine_defaults import controls, cases, check, ROOT
from sheets import text, sheet, openpng, muted, teal, ink
from run import work

names={"phone":"手机", "speaker":"音箱", "classroom":"教室", "monster":"Monster"}


def drift(name,mode,version,repeats):
    """Maximum different-pixel count across repeated identical builds."""
    if repeats<2:
        return ""
    from glass_round import load
    from itertools import combinations
    frames=[load(controls/name/mode/f"{i}-{version}"/"frame.png") for i in range(repeats)]
    return max(int((a!=b).any(axis=2).sum()) for a,b in combinations(frames,2))


def report(version, repeats, modes):
    # Preserve original records, including variance between paired runs.
    check(version,repeats,modes)
    data=read(ROOT/"controls.csv")
    summary=[]
    records=[]
    for mode in modes:
        for name in cases:
            pairs=[r for r in data if r["scene"]==name and r["mode"]==mode]
            values={}
            for b in ("r8scene",version):
                cold,warm=[],[]
                for i in range(repeats):
                    src=controls/name/mode/f"{i}-{b}"
                    item=json.loads((src/"results.json").read_text())
                    assert sha(work/b/"nine_defaults")==item["binary_sha"]
                    assert sha(src/"frame.png")==item["sha"]
                    cold.append(item["ms"][0])
                    warm.extend(item["ms"][1:])
                    records.append({k:v for k,v in item.items() if k not in ("output","cycles")})
                values[b]=(median(cold),median(warm),min(warm),max(warm))
            a,b=values["r8scene"],values[version]
            summary.append(dict(scene=name,mode=mode,pairs=len(pairs),spp=pairs[0]["spp"],
                 w=pairs[0]["w"],h=pairs[0]["h"],
                 r8_cold=round(a[0],3),new_cold=round(b[0],3),cold_pct=round((b[0]/a[0]-1)*100,3),
                 r8_warm=round(a[1],3),new_warm=round(b[1],3),warm_pct=round((b[1]/a[1]-1)*100,3),
                 r8_warm_min=round(a[2],3),r8_warm_max=round(a[3],3),new_warm_min=round(b[2],3),new_warm_max=round(b[3],3),
                 diff_pixels=max(int(r["diff_pixels"]) for r in pairs),peak=max(float(r["peak"]) for r in pairs),
                 worst_pair_db=min(float(r["pair_psnr"]) for r in pairs),
                 baseline_drift=drift(name,mode,"r8scene",repeats),trial_drift=drift(name,mode,version,repeats)))
    csvfile(ROOT/"controls-summary.csv",summary)
    csvfile(ROOT/"controls-frames.csv",records)
    timeline=out.parent.parent/".gpu-queue/log.txt"
    rows=list(leases(timeline.read_text().splitlines(),"2026-12-20 11:06:09"))
    assert rows and all(0<=r["elapsed_sec_rounded"]<=300 for r in rows)
    csvfile(ROOT/"queue.csv",rows)
    for r in summary:
        print(r["scene"],r["mode"],r["r8_cold"],r["new_cold"],r["cold_pct"],r["warm_pct"],r["diff_pixels"])
    print("tickets", [r["held"] for r in rows])
    panel(version,summary)


def panel(version,rows):
    im,d=sheet(1652,1300)
    text(d,(54,37),"默认渲染路径    /    回归检查",35,ink,True)
    text(d,(54,107),"相同场景、相同种子与采样上限    ·    未启用专用焦散开关    ·    统计原图像素差异",23,muted)
    for i,n in enumerate(cases):
        x=54+(i%2)*804
        y=190+(i//2)*540
        r,=[r for r in rows if r["scene"]==n and r["mode"]=="default"]
        text(d,(x,y),names[n],29,ink,True)
        text(d,(x+190,y+5),f'{r["w"]} × {r["h"]}     {r["spp"]} spp     {r["diff_pixels"]:,} 个像素不同',21,teal)
        rep=max((r for r in read(ROOT/"controls.csv") if r["mode"]=="default" and r["scene"]==n),
                key=lambda r:int(r["diff_pixels"]))["rep"]
        for k,b in enumerate(("r8scene",version)):
            f=openpng(controls/n/"default"/f"{rep}-{b}"/"frame.png")
            f.thumbnail((369,320),Image.Resampling.LANCZOS)
            xx=x+386*k
            text(d,(xx,y+68),"R8" if not k else "R9",23,muted,True)
            im.paste(f,(xx+(369-f.width)//2,y+109+(320-f.height)//2))
            prefix="new" if k else "r8"
            text(d,(xx,y+448),f'首帧 {r[prefix+"_cold"]/1000:.3f} 秒   热帧 {r[prefix+"_warm"]/1000:.3f} 秒',20,muted)
    im.save(ROOT/"defaults.png")


if __name__=="__main__":
    report(sys.argv[1],int(sys.argv[2]),tuple(sys.argv[3:]) or ("default",))

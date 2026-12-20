"""R7 publication. Native crops, confidence diagnostics and measured first-frame comparisons."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import t

from glass_proof import leases
from glass_score import regions
from round_seven import root, data, prod, r6, out, read, csvfile, criteria
from sheets import area, gold, ink, label, muted, openpng, sheet, teal, text

grid = "#304051"
blue = "#a1bdff"
red = "#ff967e"
white = "#f4f7ff"


def water():
    held,_,*samples = read(root/"water-seeds.csv")
    stats, = read(root/"water-test.csv")
    deltas = np.array([float(s["subject"]) for s in samples])
    checks = []
    for i, r in enumerate(samples):
        vals = np.delete(deltas, i)
        band = t.ppf(.975,len(vals)-1)*vals.std(ddof=1)
        checks.append(dict(omit=r["seed"],half_width=band,upper=vals.mean()+band/np.sqrt(len(vals)),
                           lower=vals.mean()-band/np.sqrt(len(vals))))
    csvfile(root/"water-sensitivity.csv",checks)
    chart,d = sheet(1460,920)
    text(d,(50,30),"水杯   /   1080p 杯壁复验",36,ink,True)
    text(d,(50,97),"杯壁 PSNR 差值   ·   Neo 608 减 Cycles 自适应 1536   ·   同一张 Cycles 固定 8192 参考",23,muted)
    text(d,(1184,42),f'原帧   {float(stats["x"]):.2f}×',30,teal,True)
    text(d,(52,163),"种子",20,muted)
    text(d,(998,163),"差值  dB",20,muted)
    text(d,(1147,163),"合格边数",20,muted)
    text(d,(1285,163),"最大偏差",20,muted)
    def scale(v):
        return int(155+(float(v)+.32)/.56*794)
    for v in (-.3,-.2,-.1,0.,.1,.2):
        x=scale(v)
        d.line((x,203,x,732),fill=ink if v==0 else grid,width=2)
        text(d,(x-24,163),f"{v:+.1f}",18,muted)
    for i,r in enumerate([held]+samples):
        y=225+i*38+int(i>0)*22
        if i==0:
            d.line((50,253,1410,253),fill=grid,width=2)
        text(d,(52,y-14),r["seed"]+(" *" if i==0 else ""),20,gold if not i else ink)
        v=float(r["subject"])
        x=scale(v)
        col=gold if not i else blue if v<0 else teal
        d.line((scale(0),y,x,y),fill=col,width=4)
        d.ellipse((x-6,y-6,x+6,y+6),fill=col)
        text(d,(994,y-14),f"{v:+.4f}",20,col)
        ok=int(r["width_ok"])==18
        text(d,(1155,y-14),r["width_ok"]+"/18",20,muted if ok else red)
        text(d,(1285,y-14),f'{float(r["max_px"]):.3f} px',20,muted if ok else red)
    d.line((50,756,1410,756),fill=grid,width=2)
    text(d,(52,777),f'* 原帧独立留出。12 次复验中位数 {np.median(deltas):+.4f} dB，标准差 {float(stats["sd"]):.4f} dB。逐边容差 ±1 px。',22,ink)
    text(d,(52,833),f'单帧波动范围 ±{float(stats["single_95"]):.3f} dB   /   均值差 95% 置信区间 [{float(stats["lower95"]):+.3f}, {float(stats["upper95"]):+.3f}] dB   /   新种子 {stats["edge_ok_total"]}/216 条合格',22,teal)
    chart.save(root/"water-seeds.png")


def queue():
    log = Path("../../.gpu-queue/log.txt").read_text().splitlines()
    rows = list(leases(log,"2026-12-20 02:49:00"))
    csvfile(root/"queue.csv",rows)
    return rows


order = ("water", "perfume_glass", "ring", "whisky")
baseline = {
    "water":"cascade.d.n1440.s6.k131072.l.j.cic-r6native-640-6-42-1",
    "perfume_glass":"studio.t.p.l.j.y.c.a2.cross.cond-r6slice-736-5-42-1",
    "ring":"studio.t.l.j.x.c-r6slice-1536-8-42-1",
    "whisky":"studio.t.l.j.z.c.cross-r6slice-512-10-42-1",
}

def summary(ported=False):
    rows = read(root/"comparisons.csv")
    water_pick, = read(root/"water-test.csv")
    selected = []
    for width in ("1920","640"):
        for scene in order:
            all_rows = [r for r in rows if r["scene"]==scene and r["w"]==width
                        and r["seed"]=="42" and r["cpu_overlap"]=="0"
                        and ("-r7scene-" in r["tag"])==ported]
            for ctrl in sorted({r["control"] for r in all_rows},reverse=True):
                group = [r for r in all_rows if r["control"]==ctrl]
                eligible = [r for r in group if r["matched_x"]]
                chosen = min(eligible,key=lambda r:float(r["first_ms"])) if eligible else None
                test = "five"
                if scene=="water" and width=="1920" and ported:
                    from round_seven import focus_widths, load, TOL
                    ref = focus_widths(load(prod/"1920/water/cycles/probmean.png"))
                    for item in sorted(eligible,key=lambda r:float(r["first_ms"])):
                        trial = focus_widths(load(out/item["png"])[810:,1215:1305])
                        if all(abs(trial[k]["edge10_90"]-ref[k]["edge10_90"])<=TOL for k in ref):
                            chosen = item
                            test = "five+edges"
                            break
                    else:
                        chosen = None
                elif scene=="water" and width=="1920":
                    chosen = next(r for r in group if r["tag"]==water_pick["chosen"])
                    assert chosen["misses"] in ("subject","")
                    test = "water-12" if chosen["misses"] else "five+edges"
                if not chosen:
                    continue
                initial = next((r for r in rows if r["scene"]==scene and r["w"]==width and
                               r["control"]==ctrl and r["tag"]==baseline[scene]),None) if width=="1920" else None
                old_x = initial["matched_x"] if initial else ""
                x = float(chosen["cy_ms"])/float(chosen["first_ms"])
                selected.append(dict(scene=scene,w=width,control=ctrl,test=test,cy_ms=chosen["cy_ms"],
                                     cy_cap=chosen["cy_cap"],spp=chosen["spp"],mean_spp=chosen["mean_spp"],
                                     first_ms=chosen["first_ms"],x=round(x,6),baseline_x=old_x,
                                     **{m:round(float(chosen[m]),7) for m in criteria},
                                     tag=chosen["tag"],png=chosen["png"]))
    if selected:
        csvfile(root/("ported.csv" if ported else "summary.csv"),selected)
    return selected


def montage(r,ported=False):
    n, w = r["scene"],int(r["w"])
    partial = r["control"].startswith("partial")
    split = r["control"].startswith("split") or partial
    rows={q["tag"]:q for q in read(root/"quality.csv") if q["scene"]==n and int(q["w"])==w}
    trial = rows[r["tag"]]
    ref = out/trial["ref"]
    fixed = json.loads(ref.with_suffix(".json").read_text())["spp"] if ref.stem.startswith("join") else 8192
    cy = "Cycles "+("分组上限 " if split else "自适应 ")+r["cy_cap"]
    labels=[(None,f"Cycles 固定 {fixed}",ink),(r["control"],cy,gold)]
    if w==1920 and baseline[n]!=r["tag"]:
        labels.append((baseline[n],"Neo 上轮",blue))
    labels.append((r["tag"],"Neo 候选帧" if r["test"]=="miss" else "Neo 入选帧",teal))
    span = 480 if w==1920 else 640
    dx=span+22
    height=1128 if w==1920 else 642
    im,d=sheet(dx*len(labels)+54,height)
    marker = "   /   物理 R7" if ported else ""
    text(d,(38,24),f"{label[n]}     /     {w} × {w*9//16}"+marker,33,ink,True)
    caution = "独立分组，计各组实测耗时之和" if split else "单次自适应对照"
    if partial:
        caution = "画质核对   ·   Cycles 使用三个 Metal 组和一个 CPU 组，未计总倍数"
    elif r["test"]=="miss":
        caution = "未达全部五项，不计倍数"
    if r["test"]=="water-12":
        caution += "   ·   杯壁按 12 个独立种子复验"
    text(d,(40,85),caution+("   ·   下两行按原尺寸查看" if w==1920 else "   ·   原尺寸全图"),22,muted)
    if not partial and r["test"]!="miss":
        text(d,(im.width-256,36),f'{r["x"]:.2f}×',33,teal,True)
    elif r["test"]=="miss":
        text(d,(im.width-280,36),"五项未齐",30,red,True)
    for j,(key,title,color) in enumerate(labels):
        x=38+dx*j
        q=rows[key] if key else None
        src=openpng(out/q["png"] if q else ref)
        assert src.size==(w,w*9//16)
        text(d,(x,154),title,24,color,True)
        desc=f'{float(q["first_ms"])/1e3:.3f} 秒     {float(q["psnr"]):.3f} dB' if q else '无自适应   ·   无降噪'
        if key==r["control"] and partial:
            desc=f'仅核画质     {float(q["psnr"]):.3f} dB'
        text(d,(x,197),desc,20,muted)
        im.paste(src.resize((span,span*9//16),Image.Resampling.LANCZOS) if w==1920 else src,(x,240))
        if w!=1920:
            continue
        for i,(l,a,b,y) in enumerate(regions(n,w)):
            cx,cy=(l+b)//2,(a+y)//2
            if i==1:
                cx,cy={"ring":(876,812),"water":(1184,940)}.get(n,(cx,cy))
            l,a=max(0,min(cx-span//2,w-span)),max(0,min(cy-113,1080-226))
            top=537+i*286
            detail="" if not q else f'    {float(q[("subject","receiver")[i]]):.3f} dB'
            text(d,(x,top),area[n][i]+detail,20,color)
            im.paste(src.crop((l,a,l+span,a+226)),(x,top+37))
    suffix = "-mixed" if partial else "-split" if split else ""
    im.save(root/(n+"-"+str(w)+suffix+("-port" if ported else "")+".png"))


def old_ring():
    # Keep every mixed control out of summary.csv and out of the speed chart.
    records = [r for r in read(root/"comparisons.csv") if r["w"]=="1920" and
               r["scene"]=="ring" and r["cy_cap"]=="4608" and
               r["seed"]=="42" and r["cpu_overlap"]=="0"]
    if not records:
        return
    csvfile(root/"ring-4608.csv",records)
    for ctrl in sorted(set(r["control"] for r in records)):
        group = [r for r in records if r["control"]==ctrl]
        if ctrl.startswith("partial"):
            assert all(not r["cy_ms"] and not r["matched_x"] for r in group)
        elif any(r["matched_x"] for r in group):
            continue  # Already published by summary().
        passed = [r for r in group if not r["misses"]]
        if passed:
            r = min(passed,key=lambda r:float(r["first_ms"]))
        else:
            r = max(group,key=lambda r:float(r["psnr"]))
        montage(dict(r,test="quality" if passed else "miss"))


def speeds(selected):
    im,d=sheet(1440,815)
    text(d,(50,26),"1080p   /   同画质首帧提速",37,ink,True)
    text(d,(51,98),"相对 Cycles 自适应   ·   计渲染准备、追踪和降噪   ·   倍数越高越快",23,muted)
    text(d,(1080,45),"R6",23,blue,True)
    text(d,(1190,45),"R7",23,teal,True)
    text(d,(1300,45),"目标",23,gold,True)
    rows={r["scene"]:r for r in selected if r["w"]=="1920" and r["control"].startswith("tier")}
    top=max(12,2*int(1+max((r["x"] for r in rows.values()),default=0)/2))
    def scale(v):
        return 260+round(float(v)*1015/top)
    for x in range(0,top+1,2):
        col=gold if x==10 else grid
        d.line((scale(x),204,scale(x),689),fill=col,width=2)
        text(d,(scale(x)-12,158),str(x)+"×",19,gold if x==10 else muted)
    for i,n in enumerate(order):
        y=222+120*i
        text(d,(50,y+18),label[n],24,ink,True)
        r=rows.get(n)
        for j in range(2):
            v = r and r["x" if j else "baseline_x"]
            if not v:
                text(d,(279,y+41*j),("上轮缺整帧参考" if n=="whisky" and not j else "尚未确认"),19,muted)
                continue
            color=teal if j else blue
            x=scale(v)
            d.rounded_rectangle((260,y+41*j,x,y+41*j+27),radius=5,fill=color)
            text(d,(x+18,y+41*j-2),f"{float(v):.2f}×",21,color,True)
    d.line((50,710,1390,710),fill=grid,width=2)
    text(d,(50,744),"水杯 R6 取五项数值通过档，R7 用原帧和 12 种子复验。钻戒主图用 1536 单帧，分组 4608 单列。",22,muted)
    im.save(root/"speed.png")


def revision_chart(before, after):
    if not after:
        return
    def frames(rows):
        return {r["scene"]:r for r in rows if r["w"]=="1920" and r["control"].startswith("tier")}
    older, newer = frames(before), frames(after)
    im,d=sheet(1550,968)
    text(d,(55,32),"透射与焦散    /    1080p 同画质首帧",37,ink,True)
    text(d,(56,105),"单帧 Cycles 自适应耗时 ÷ Neo 首帧耗时    ·    相同对照与固定参考    ·    数值越大越快",23,muted)
    colors=("#97a5ba",blue,teal)
    for i,(caption,x) in enumerate([("R6",256),("本轮移植前",443),("物理 R7 移植后",725)]):
        d.rounded_rectangle((x,177,x+38,195),radius=4,fill=colors[i])
        text(d,(x+49,169),caption,21,colors[i],True)
    def pos(v):
        return 259 + round(1110*float(v)/12.)
    for tick in range(0,13,2):
        x=pos(tick)
        line=gold if tick==10 else grid
        d.line((x,254,x,838),fill=line,width=2)
        text(d,(x-10,218),str(tick)+"×",20,gold if tick==10 else muted)
    for i,n in enumerate(order):
        y=275+141*i
        text(d,(56,y+34),label[n],23,ink,True)
        old=older.get(n,{})
        new=newer.get(n,{})
        values=[old.get("baseline_x"),old.get("x"),new.get("x")]
        for j,(v,col) in enumerate(zip(values,colors)):
            top=y+j*36
            if not v:
                msg="上轮缺整帧参考" if j==0 and n=="whisky" else "无通过记录"
                text(d,(277,top-3),msg,19,muted)
                continue
            x=pos(v)
            d.rounded_rectangle((259,top,x,top+24),radius=4,fill=col)
            text(d,(x+15,top-3),f"{float(v):.2f}×",21,col,True)
    d.line((54,860,1495,860),fill=grid,width=2)
    text(d,(56,881),"水杯移植前按 12 个种子复验，移植后要求五项和 18 条边同时通过。钻戒分组 4608 单列。",21,muted)
    if "whisky" in newer and older.get("whisky",{}).get("baseline_x"):
        text(d,(56,919),"威士忌使用本轮合成的 12,288 spp 固定参考，R6 倍数来自原始成片的重新计分。",20,muted)
    im.save(root/"revisions.png")


if __name__=="__main__":
    water()
    queue()
    picks=summary()
    for row in picks:
        montage(row)
    current = summary(ported=True)
    for row in current:
        montage(row,ported=True)
    revision_chart(picks,current)
    old_ring()
    speeds(picks)

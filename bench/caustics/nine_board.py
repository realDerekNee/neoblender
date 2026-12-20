"""AgX review panels and speed chart. Read completed measurements only."""
from pathlib import Path
from statistics import median
import sys

from PIL import Image

from nine_run import ROOT
from nine_score import criteria, read, csvfile, r7, out
from glass_score import regions
from sheets import area, gold, ink, label, muted, openpng, sheet, teal, text

names = ("whisky", "perfume_glass", "ring", "water")
old = {r["scene"]: r for r in read(r7/"ported.csv") if r["w"]=="1920"}
control = {r["scene"]: r for r in read(r7/"quality.csv") if r["w"]=="1920" and r["role"]=="cycles"}
blue = "#9bbfff"
red = "#f49b98"


def group(tag):
    # Tag includes the seed and number of measured frames.
    return tag.rsplit("-",2)[0]


def summary(picks, dest):
    q={(r["scene"],r["tag"]):r for r in read(ROOT/"quality.csv")}
    trials=read(ROOT/"compare.csv")
    rows=[]
    for n in names:
        prior=old[n]
        stock=prior["tag"].replace("-r7scene-","-r8scene-")
        b,=[r for r in trials if r["scene"]==n and r["tag"]==stock]
        c=control[n]
        assert b["x"] and c["ref_sha"]==b["ref_sha"]
        config,seeds=picks[n]
        assert seeds in ([42],[101,353,587])
        chosen=[r for r in trials if r["scene"]==n and group(r["tag"])==config and int(r["seed"]) in seeds]
        assert sorted(int(r["seed"]) for r in chosen)==sorted(seeds),config
        for v in chosen:
            assert v["x"] and not v["miss"] and v["ref_sha"]==c["ref_sha"],v["tag"]
            assert all(float(v[m])>=0 for m in criteria)
            if n=="water":
                assert int(v["edge_ok"])==18 and float(v["peak_px"])<=1
        chosen.sort(key=lambda v:float(v["first_ms"]))
        mid=chosen[len(chosen)//2]
        ms=median(float(v["first_ms"]) for v in chosen)
        cy=float(c["first_ms"])
        worst={m:min(float(v[m]) for v in chosen) for m in criteria}
        rows.append(dict(scene=n,previous_x=prior["x"],baseline_ms=b["first_ms"],baseline_x=b["x"],
                         cy_ms=cy,cap=mid["cap"],setting=config,seeds=" ".join(map(str,seeds)),
                         median_ms=ms,x=round(cy/ms,6),min_x=min(float(v["x"]) for v in chosen),
                         max_x=max(float(v["x"]) for v in chosen),extra_ms=round(ms-cy/10,3),
                         mean_spp=median(float(v["mean_spp"]) for v in chosen),
                         trace_ms=median(float(v["trace_ms"]) for v in chosen),
                         trace_base=b["trace_ms"],baseline_ns=b["ns"],
                         ns=median(float(v["ns"]) for v in chosen),**worst,
                         edge_ok=mid["edge_ok"],peak_px=max(float(v["peak_px"]) for v in chosen) if n=="water" else "",
                         display_tag=mid["tag"],ref_sha=mid["ref_sha"]))
        if dest==ROOT and len(seeds)==1:
            for metric in ("x","min_x","max_x","extra_ms"):
                rows[-1][metric]=""
        panel(dest, n, c, q[n,stock], q[n,mid["tag"]], len(seeds))
    csvfile(dest/"summary.csv",rows)
    speeds(dest,rows)
    for r in rows:
        print(r["scene"],r["setting"],r["x"],r["extra_ms"],*(r[k] for k in criteria))


def panel(dest,n,cy,base,row,count):
    im,d=sheet(2050,1114)
    text(d,(36,24),label[n]+"    /    1920 × 1080",34,ink,True)
    text(d,(36,87),"同一曝光与 AgX 显示变换    ·    下两排为原尺寸裁切    ·    局部分数按完整验收框计算",22,muted)
    text(d,(1510,31),"仅展示筛选帧" if count==1 else f"按耗时排序的中间帧   /   {count} 个种子",25,teal,True)
    fixed=12288 if n=="whisky" else 8192
    cols=[(None,f"Cycles  固定 {fixed}",ink),(cy,"Cycles  自适应 "+cy["cap"],gold),
          (base,"R8  原配置",blue),(row,("筛选配置" if count==1 else "入选配置")+"  ·  种子 "+row["seed"],teal)]
    for j,(r,title,color) in enumerate(cols):
        x=36+j*500
        src=openpng(out/(r["png"] if r else cy["ref"]))
        assert src.size==(1920,1080)
        text(d,(x,145),title,25,color,True)
        desc=f'{float(r["first_ms"])/1000:.3f} 秒    {float(r["psnr"]):.3f} dB' if r else "不降噪   ·   只用于画质评估"
        text(d,(x,187),desc,21,muted)
        im.paste(src.resize((480,270),Image.Resampling.LANCZOS),(x,228))
        for i, (a,b,c,e) in enumerate(regions(n,1920)):
            cx,cy0=(a+c)//2,(b+e)//2
            if i==1:
                cx,cy0={"ring":(876,812),"water":(1184,940)}.get(n,(cx,cy0))
            left=max(0,min(1440,cx-240))
            top=max(0,min(854,cy0-113))
            y=526+i*284
            metric=("subject","receiver")[i]
            text(d,(x,y),area[n][i]+(f'    {float(r[metric]):.3f} dB' if r else ""),21,color)
            im.paste(src.crop((left,top,left+480,top+226)),(x,y+39))
    im.save(dest/(n+".png"))


def speeds(dest,rows):
    im,d=sheet(1572,1012)
    text(d,(60,43),"玻璃与焦散    /    1080p 同画质首帧",39,ink,True)
    text(d,(60,122),"Cycles 自适应耗时 ÷ Neo 耗时     ·     同一组固定参考、五项验收     ·     水杯另查 18 条亮带边缘",23,muted)
    for xx,name,color in [(60,"上轮已报",muted),(335,"R8 原配置复测",blue),(664,"本轮入选",teal)]:
        d.rounded_rectangle((xx,199,xx+39,216),4,fill=color)
        text(d,(xx+53,187),name,24,color)
    def x(v):
        return 320+round(v*92)
    for k in [0,2,4,6,8,10,12]:
        d.line((x(k),274,x(k),886),fill=gold if k==10 else "#2a394c",width=2)
        text(d,(x(k)-15,231),str(k)+"×",21,gold if k==10 else muted)
    for i,row in enumerate(rows):
        y=290+i*151
        text(d,(60,y+11),label[row["scene"]],29,ink,True)
        text(d,(60,y+62),f'{row["median_ms"]/1000:.3f} 秒' if row["x"] else "复验未过",23,muted)
        for j,(key,color) in enumerate([("previous_x",muted),("baseline_x",blue),("x",teal)]):
            if not row[key]:
                text(d,(x(0)+12,y+j*39-7),"三种子未全部通过，不报倍数",22,red)
                continue
            last=x(float(row[key]))
            yy=y+j*39
            d.rounded_rectangle((x(0),yy,last,yy+20),5,fill=color)
            text(d,(last+13,yy-8),f'{float(row[key]):.2f}×',23,color,True)
    footer="筛选帧仅用种子 42，尚未做独立种子验证。" if all(len(r["seeds"].split())==1 for r in rows) else "按各场景通过验收的固定配置统计首帧中位数，种子及波动范围见表。"
    text(d,(60,920),footer,23,muted)
    im.save(dest/"speed.png")


def main():
    preview=len(sys.argv)==1
    if preview:
        dest=ROOT/"screen"
        picks={s:(tag,[42]) for s,tag in {
            "whisky":"studio.t.l.j.z.c.cross.thin.cond-r8scene-320-10",
            "perfume_glass":"studio.t.p.l.j.y.c.a2.cross.cond.thin.h-r8scene-736-7",
            "ring":"studio.t.l.j.x.c.thin.a2.plane-r8scene-1408-9",
            "water":"cascade.d.n1440.s6.k131072.l.j.cic-r8scene-640-6",
        }.items()}
    else:
        dest=ROOT
        picks={s:(cfg,list(map(int,seeds))) for s,cfg,*seeds in
               (line.split() for line in Path(sys.argv[1]).read_text().splitlines() if line)}
    dest.mkdir(exist_ok=True)
    summary(picks,dest)


if __name__=="__main__":
    main()

def width_sheet(setting):
    selected=[r for r in read(ROOT/"water-edges.csv") if r["setting"]==setting and r["seed"]!="42"]
    if len(selected)!=54:
        raise ValueError("All three complete water profiles required")
    im,d=sheet(1620,1086)
    text(d,(55,34),"水杯焦散     /     亮带边缘宽度偏差",40,ink,True)
    text(d,(55,110),"10%–90% 亮度过渡宽度    ·    Neo 减去 Cycles 局部 131,072 spp    ·    单位为像素",24,muted)
    palette={"101":teal,"353":gold,"587":blue}
    for i,(key,col) in enumerate(palette.items()):
        x=60+i*240
        d.ellipse((x,191,x+18,209),fill=col)
        text(d,(x+31,182),"种子 "+key,22,col,True)
    text(d,(980,181),"负值偏窄，正值偏宽     /     容差 ±1 px",22,muted)
    columns=sorted(set(int(v["x"]) for v in selected))
    for panel,side in enumerate(("upper","lower")):
        top=257+panel*370
        text(d,(60,top-4),"上侧" if panel==0 else "下侧",26,ink,True)
        for j,v in enumerate((1,.5,0,-.5,-1)):
            y=top+25+61*j
            col=red if abs(v)==1 else muted if v==0 else "#354458"
            d.line((222,y,1540,y),col,2 if v==0 else 1)
            text(d,(144,y-16),f"{v:+.1f}" if v else " 0.0",21,muted)
        for i,v in enumerate(columns):
            x=286+i*148
            text(d,(x-26,top+285),str(v),20,muted)
            for k,(seed,col) in enumerate(palette.items()):
                row,=[a for a in selected if int(a["x"])==v and a["side"]==side and a["seed"]==seed]
                delta=float(row["delta_px"])
                xx=x+22*(k-1)
                y=top+147-round(delta*122)
                d.ellipse((xx-8,y-8,xx+8,y+8),fill=col)
    text(d,(58,1007),"横坐标为图像列号",22,muted)
    peak=max(abs(float(r["delta_px"])) for r in selected)
    total=sum(int(r["ok"]) for r in selected)
    text(d,(845,1004),f"{total}/54 通过      最差绝对偏差 {peak:.4f} px",26,teal,True)
    im.save(ROOT/"widths.png")
    return [sum(abs(float(r[col]))<=1 for r in selected) for col in ("delta_half_a","delta_half_b")]

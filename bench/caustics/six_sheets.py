"""Publish R6 head-to-head comparisons at the frozen Cycles tiers."""
from pathlib import Path
import math

from PIL import Image
from glass_proof import leases
from glass_score import regions
from round_six import csvfile, out, read, root, TOL
from sheets import area, gold, ink, label, muted, openpng, sheet, teal, text

blue = "#92b7ec"
grid = "#2a384c"
red = "#ff947b"


def stats():
    product = root / "product6"
    current = read(product / "summary.csv")
    q = read(product / "quality.csv")
    prev = read(root / "quality.csv")
    result = []
    for r in current:
        if r["w"] != "1920":
            continue
        n = r["scene"]
        old = next(row for row in read(root / "summary.csv")
                   if row["w"]=="1920" and row["scene"]==n)
        films = {row["tag"]:row for row in q if row["w"]=="1920" and row["scene"]==n}
        prior = next(row for row in prev if row["w"]=="1920" and row["scene"]==n and row["tag"]==old["r5_tag"])
        films[prior["tag"]] = prior
        row = dict(w="1920",scene=n,cy_cap=r["cap"],cy_tag="tier"+r["cap"],r4_x=old["r4_x"],r5_x=old["r5_x"],
                   r5_tag=prior["tag"],tag=r["tag"],x=float(r["x"] or 0),new_ms=float(r["ms"]))
        montage(row,films)
        result.append(row)
    crops = read(product/"whisky-crop.csv")
    if crops and not any(row["scene"]=="whisky" for row in result):
        old = next(row for row in read(root/"summary.csv") if row["w"]=="1920" and row["scene"]=="whisky")
        result.append(dict(w="1920",scene="whisky",cy_cap="512",r4_x=old["r4_x"],r5_x=old["r5_x"],
                           x=0,missing=True))
        whisky_sheet(product,crops)
    return result


def whisky_sheet(folder, crops):
    img,d=sheet(1990,1082)
    text(d,(38,26),"威士忌    /    1920 × 1080",35,ink,True)
    text(d,(38,85),"上排为完整帧。下排只比较有独立 8192 参考的底部 270 行，局部数字不用于全图验收。",22,muted)
    text(d,(1546,36),"缺整帧参考    ·    不计倍数",25,red,True)
    def order(r):
        return 0 if r["role"]=="cycles" else 1 if "r6native" in r["tag"] else 3 if ".cond-" in r["tag"] else 2
    columns=sorted(crops,key=order)[:4]
    width=1900//len(columns)
    span=min(600,width-18)
    for i,row in enumerate(columns):
        x=38+i*width
        full=openpng(folder/row["png"])
        name=["Cycles 自适应","Neo 移植首帧","Neo 材质查表","Neo 条件期望"][order(row)]
        col=gold if not i else teal
        text(d,(x,140),name+"   ·   "+row["cap"],24,col,True)
        text(d,(x,180),f'{float(row["ms"])/1000:.3f} s   ·   杯底 {float(row["patch_psnr"]):.2f} dB',20,muted)
        img.paste(full.resize((span,span*9//16),Image.Resampling.LANCZOS),(x,222))
        text(d,(x,580),"杯底反射   ·   原尺寸",19,col)
        img.paste(full.crop((960-span//2,834,960+(span+1)//2,1032)),(x,619))
    text(d,(38,845),"Cycles 固定 8192 局部参考   ·   原尺寸",20,ink,True)
    for i in range(2):
        im=openpng(folder/f"1920/whisky/cycles/band{1-i}.png")
        top,bot=max(24,i*135),min(222,(i+1)*135)
        img.paste(im.crop((0,top-i*135,1920,bot-i*135)),(36,875+top-24))
    img.save(folder/"whisky.png")


def montage(row, q):
    n = row["scene"]
    canvas, draw = sheet(1990, 1082)
    text(draw, (36,24),label[n]+"    /    1920 × 1080",35,ink,True)
    text(draw, (38,85),"各版本独立 8192 参考    ·    两处 1∶1 局部    ·    R5 仅供历史对照，当前倍数取右侧 R6 与同设置 Cycles",21,muted)
    verdict = f"五项通过     {row['x']:.2f}×" if row["x"] else "未达五项"
    text(draw, (1563,33),verdict,30,teal if row["x"] else red,True)
    for i,(key,title,col) in enumerate([(None,"Cycles 固定 8192",ink),(row["cy_tag"],"Cycles R6 自适应 "+row["cy_cap"],gold),
                                       (row["r5_tag"],"R5 复测",blue),(row["tag"],"Neo R6",teal)]):
        x=36+485*i
        r=q.get(key)
        im=openpng(out/(r["png"] if r else q[row["tag"]]["ref"]))
        assert im.size==(1920,1080)
        text(draw,(x,144),title,24,col,True)
        t=float(row["new_ms"]) if i==3 else float(r["first_ms"]) if r else None
        desc=f"{t/1000:.3f} s    ·    {float(r['psnr']):.3f} dB" if r else "独立种子 117    ·    无降噪"
        text(draw,(x,186),desc,21,muted)
        canvas.paste(im.resize((460,259),Image.Resampling.LANCZOS),(x,232))
        for j,(l,a,b,d) in enumerate(regions(n,1920)):
            cx,cy=(l+b)//2,(a+d)//2
            if j == 1:
                cx,cy={"ring":(876,812),"water":(1184,915)}.get(n,(cx,cy))
            l=max(0,min(cx-230,1460))
            a=max(0,min(cy-108,864))
            y=516+j*277
            val=("    "+format(float(r[("subject","receiver")[j]]),".3f")+" dB") if r else ""
            text(draw,(x,y),area[n][j]+val,20,col)
            canvas.paste(im.crop((l,a,l+460,a+216)),(x,y+38))
    canvas.save(root/"product6"/(n+".png"))


def visual_checks():
    """Native crops for the faster and more conservative settings, before rounding scores."""
    prod=root/"product6"
    selected=read(prod/"summary.csv")
    q=read(prod/"quality.csv")
    checks=[
        ("ring","钻戒    /    切面、暗部与戒圈",[(780,68),(565,901),(805,747)],
         ["studio.t.l.j.x.c.a2-r6slice-1792-9-42-1","studio.t.l.j.x.c-r6slice-2048-7-42-1"]),
        ("water","水杯    /    杯壁、接触区与亮带",[(559,332),(955,712),(1110,865)],
         ["cascade.d.n1440.s6.k81920.l.j.cic-r6native-608-5-42-1",
          "cascade.d.n1440.s6.k131072.l.j.cic-r6native-768-5-42-1"]),
        ("perfume_glass","暗场香水    /    瓶肩、瓶身与倒影",[(770,312),(771,531),(775,881)],
         ["studio.t.p.l.j.y.c.a2.cross.cond-r6slice-512-6-42-1",
          "studio.t.p.l.j.y.c.a2.cross.cond-r6slice-736-5-42-1"]),
    ]
    for n,title,regions_,tags in checks:
        src={r["tag"]:r for r in q if r["w"]=="1920" and r["scene"]==n}
        if not all(t in src for t in tags) or "tier1536" not in src:
            continue
        film=next((r for r in selected if r["w"]=="1920" and r["scene"]==n),None)
        if film and film["tag"] not in tags:
            tags.append(film["tag"])
        canvas,d=sheet(76+423*(len(tags)+2),835)
        text(d,(37,25),title,33,ink,True)
        text(d,(39,84),"同位置原尺寸，未做差值增强。Neo 标注采样上限和实测首帧秒数。",21,muted)
        for i,key in enumerate([None,"tier1536",*tags]):
            x=38+i*423
            row=src.get(key)
            name="Cycles 固定 8192" if i==0 else "Cycles 自适应 1536" if i==1 else (
                f'Neo {row["cap"]}    ·    {float(row["first_ms"])/1000:.3f} s')
            col=ink if i==0 else gold if i==1 else teal if film and key==film["tag"] else blue
            text(d,(x,140),name,23,col,True)
            full=openpng(out/(row["png"] if row else src[tags[0]]["ref"]))
            for j,(l,t) in enumerate(regions_):
                canvas.paste(full.crop((l,t,l+409,t+178)),(x,190+j*201))
        canvas.save(prod/(n+"-detail.png"))


def water_checks():
    """Fixed review list, separate from the automatic five-metric gate."""
    folder=root/"product6"
    tags=[f"cascade.d.n1440.s6.k131072.l.j.cic-r6native-{s}-42-1"
          for s in ("640-6","608-6","608-7")]
    q={r["tag"]:r for r in read(folder/"quality.csv") if r["scene"]=="water" and r["w"]=="1920"}
    if "tier1536" not in q or not all(k in q for k in tags):
        return
    gaps={r["tag"]:r for r in read(folder/"comparisons.csv") if r["scene"]=="water"
          and r["w"]=="1920" and r["target"]=="1"}
    edge={r["tag"]:r for r in read(folder/"edge.csv") if r["reference"]=="mean"}
    focus={r["tag"]:r for r in read(folder/"focus-summary.csv")}
    if not all(t in focus for t in tags):
        return
    records=[]
    canvas,d=sheet(2186,1210)
    text(d,(38,24),"水杯   /   同一光子预算下的三档相机采样",34,ink,True)
    text(d,(39,85),"原尺寸局部    ·    亮带以独立 131072 spp 验收    ·    Δ 为相对 Cycles 自适应的杯壁 PSNR 差    ·    各档光子数均为 134217728",21,muted)
    for i,t in enumerate([None,"tier1536",*tags]):
        x=38+424*i
        a=q.get(t)
        im=openpng(out/(a["png"] if a else q[tags[0]]["ref"]))
        if i<2:
            title="Cycles 8192" if not i else "Cycles 自适应 1536"
            description="独立固定参考" if not i else f'{float(a["first_ms"])/1000:.3f} s    ·    对照'
            score="不降噪" if not i else f'杯壁 {float(a["subject"]):.5f} dB'
            col=ink if not i else gold
        else:
            g=gaps[t]
            assert not int(g["cpu_overlap"])
            ratio=float(g["cy_ms"])/float(g["first_ms"])
            title=f'Neo {a["cap"]}    /    阈值 0.00{t.split("-")[3]}'
            description=f'{float(g["first_ms"])/1000:.3f} s    ·    {ratio:.2f}×    ·    亮带 {focus[t]["within"]}/18'
            score=f'杯壁 Δ {float(g["subject"]):+.5f} dB'
            col=teal if not g["misses"] else blue
            records.append(dict(tag=t,ms=g["first_ms"],observed_x=ratio,misses=g["misses"],
                                subject=g["subject"],psnr=g["psnr"],ssim=g["ssim"],
                                edge=g["edge"],receiver=g["receiver"],p99=a["subject_p99"],
                                within_32k=edge[t]["within"],worst_32k=edge[t]["worst"],
                                within_131k=focus[t]["within"],worst_131k=focus[t]["worst"]))
        text(d,(x,144),title,23,col,True)
        text(d,(x,184),description,20,muted)
        text(d,(x,217),score,20,col)
        for j,(l,top) in enumerate([(706,85),(561,282),(790,654),(1093,849)]):
            canvas.paste(im.crop((l,top,l+411,top+213)),(x,270+j*230))
    csvfile(folder/"water-review.csv",records)
    canvas.save(folder/"water-review.png")


def speed(summary):
    rows=[r for r in summary if r["w"]=="1920"]
    if len(rows)!=4:
        return
    image,d=sheet(1560,914)
    text(d,(47,26),"1080p    /    四景首帧加速",41,ink,True)
    text(d,(50,100),"R4、R5 使用旧参数。钻戒对照上限由 4608 改为 1536。R6 关闭钳制和光泽过滤，光泽上限 8。",23,muted)
    upper=max(12,2*math.ceil(max(float(r[k] or 0) for r in rows for k in ("r4_x", "r5_x", "x"))/2)+2)
    def px(t):
        return 344+round(1112*t/upper)
    for j,(name,color) in enumerate((("R4",muted),("R5 复测",blue),("R6",teal))):
        x=1048+j*159
        d.rounded_rectangle((x,53,x+32,66),5,fill=color)
        text(d,(x+44,44),name,19,color,True)
    for t in range(0,upper+1,2 if upper<=24 else 4):
        x=px(t)
        text(d,(x-13,161),f"{t}×",19,gold if t==10 else muted)
        d.line((x,198,x,844),fill=gold if t==10 else grid,width=2)
    d.line((px(10),198,px(10),844),fill=gold,width=2)
    for j,r in enumerate(rows):
        y=212+j*161
        text(d,(50,y+18),label[r["scene"]],26,ink,True)
        text(d,(51,y+64),f"R6 对照上限 {r['cy_cap']}",18,muted)
        for i,(k,c) in enumerate((("r4_x",muted),("r5_x",blue),("x",teal))):
            val=float(r[k] or 0)
            a=y+i*39
            if val:
                d.rounded_rectangle((px(0),a,px(val),a+21),5,fill=c)
            reviews=read(root/"product6/water-review.csv") if k=="x" and r["scene"]=="water" else []
            if reviews and all(v["within_131k"]=="18" for v in reviews):
                tip=px(float(reviews[-1]["observed_x"]))
                d.line((px(val),a+11,tip,a+11),fill=ink,width=3)
                d.ellipse((tip-7,a+4,tip+7,a+18),fill=ink)
                text(d,(tip+15,a-7),f'{val:.2f}×  /  {float(reviews[-1]["observed_x"]):.2f}×',19,c,True)
            else:
                text(d,(px(val)+14,a-6),f"{val:.2f}×" if val else ("缺整帧参考" if r.get("missing") else "未达标"),22,c,True)
    screen=read(root/"product6/water-screen.csv")
    caption="金线为 10× 目标。水杯柱表示全图五项，亮带 18 条边单独验收。"
    if screen and any(r["within_131k"]=="18" for r in screen):
        first=screen[0]
        caption=f"金线为 10×。水杯 R6 柱另要求对 131072 spp 的 18 条边全过。仅看五项最快 {float(first['five_x']):.2f}×，亮带 {first['within_131k']}/18。"
    if (root/"product6/water-review.csv").exists():
        caption="金线为 10×。水杯柱为五项全过，白点为杯壁低 0.034 dB 的目检档。两档对 131072 spp 亮带均过 18/18。"
    text(d,(50,854),caption,20,gold)
    image.save(root/"product6/speed.png")


def edge_chart(summary, focus=False, review=False):
    row=next(r for r in summary if r["scene"]=="water" and r["w"]=="1920")
    data=[r for r in read(root/"product6/flanks.csv") if r["right9"]=="1"]
    if focus:
        data=[{**r,"reference":"mean"} for r in read(root/"product6/focus.csv")]
    if review:
        last=read(root/"product6/water-review.csv")[-1]
        current=(last["tag"],f'R6 {float(last["observed_x"]):.2f}×',teal)
    else:
        current=(row["tag"],f'R6 {row["x"]:.2f}×',teal)
    series=[(row["cy_tag"],"Cycles 自适应",gold),(row["r5_tag"],"R5",blue),current]
    img,d=sheet(1572,840)
    text(d,(48,26),"水杯    /    逐条亮带宽度偏差",36,ink,True)
    count="131072" if focus else "32768"
    text(d,(50,95),f"10% 到 90% 的宽度    ·    相对 Cycles {count} spp 线性平均    ·    正值偏宽，负值偏窄    ·    单位为像素",21,muted)
    for j,(_,name,c) in enumerate(series):
        text(d,(965+j*184,43),name,22,c,True)
    shifts = [float(r["delta"]) for r in data if r["reference"]=="mean" and r["tag"] in {p[0] for p in series}]
    bottom, top = min(-2,math.floor(min(shifts))), max(2,math.ceil(max(shifts)))
    step = max(1, math.ceil((top-bottom)/11))
    for s,side in enumerate(("upper","lower")):
        x=110+s*740
        text(d,(x,158),"上侧" if not s else "下侧",25,ink,True)
        def y(t):
            return round(220+508*(top-t)/(top-bottom))
        d.rectangle((x,y(TOL),x+646,y(-TOL)),fill="#193a3e")
        for t in sorted({0, *range(bottom,top+1,step)}):
            d.line((x,y(t),x+646,y(t)),fill=muted if not t else grid,width=1)
            text(d,(x-38,y(t)-14),str(t),18,muted)
        for i in range(9):
            xx=x+35+i*72
            text(d,(xx-23,762),str(1249+3*i),18,muted)
            for j,(tag,_,c) in enumerate(series):
                r=next(row for row in data if row["tag"]==tag and row["reference"]=="mean" and
                       row["side"]==side and int(row["x"])==1249+3*i)
                yy=y(float(r["delta"]))
                cx=xx+14*(j-1)
                d.line((cx,y(0),cx,yy),fill=c,width=2)
                d.ellipse((cx-5,yy-5,cx+5,yy+5),fill=c)
    text(d,(49,802),"横轴为原图列号。绿色区域为预设的 ±1 px，逐条检查。",18,teal)
    name="focus" if focus else "edges"
    img.save(root/"product6"/(name+("-review" if review else "")+".png"))


if __name__ == "__main__":
    rows=stats()
    water_checks()
    speed(rows)
    visual_checks()
    if len(rows)==4 and any(r["reference"]=="mean" for r in read(root/"product6/edge.csv")):
        edge_chart(rows)
        if (root/'product6/focus.csv').exists():
            edge_chart(rows,True)
            if (root/"product6/water-review.csv").exists():
                edge_chart(rows,True,True)
                edge_chart(rows,False,True)
    log=Path("/Users/dereknee/Documents/flowith/.gpu-queue/log.txt")
    csvfile(root/"queue.csv",list(leases(log.read_text().splitlines(),"2026-12-19 20:50:36")))

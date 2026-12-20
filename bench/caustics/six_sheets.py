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
    return result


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


def speed(summary):
    rows=[r for r in summary if r["w"]=="1920"]
    if len(rows)!=4:
        return
    image,d=sheet(1560,914)
    text(d,(47,26),"1080p    /    四景首帧加速",41,ink,True)
    text(d,(50,100),"R4、R5 沿用旧传输参数    ·    R6 与 Cycles 均关闭钳制和光泽过滤，光泽上限为 8    ·    含准备、追踪与降噪",23,muted)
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
        text(d,(51,y+64),f"自适应上限 {r['cy_cap']}",18,muted)
        for i,(k,c) in enumerate((("r4_x",muted),("r5_x",blue),("x",teal))):
            val=float(r[k] or 0)
            a=y+i*39
            if val:
                d.rounded_rectangle((px(0),a,px(val),a+21),5,fill=c)
            text(d,(px(val)+14,a-6),f"{val:.2f}×" if val else "未达标",22,c,True)
    text(d,(50,854),"金线为 10× 目标。水杯柱表示全图五项，亮带 18 条边单独验收。",20,gold)
    image.save(root/"product6/speed.png")


def edge_chart(summary):
    row=next(r for r in summary if r["scene"]=="water" and r["w"]=="1920")
    data=[r for r in read(root/"product6/flanks.csv") if r["right9"]=="1"]
    series=[(row["cy_tag"],"Cycles 自适应",gold),(row["r5_tag"],"R5",blue),(row["tag"],"R6",teal)]
    img,d=sheet(1572,840)
    text(d,(48,26),"水杯    /    逐条亮带宽度偏差",36,ink,True)
    text(d,(50,95),"10% 到 90% 的宽度    ·    相对多种子线性平均后的 Cycles    ·    正值偏宽，负值偏窄    ·    单位为像素",21,muted)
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
    img.save(root/"product6/edges.png")


if __name__ == "__main__":
    rows=stats()
    speed(rows)
    if len(rows)==4 and any(r["reference"]=="mean" for r in read(root/"product6/edge.csv")):
        edge_chart(rows)
    log=Path("/Users/dereknee/Documents/flowith/.gpu-queue/log.txt")
    csvfile(root/"queue.csv",list(leases(log.read_text().splitlines(),"2026-12-19 20:50:36")))

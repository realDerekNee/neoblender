"""Use only measured films. Each inset is a 1:1 crop of the 1080p AgX export."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from glass_round import out, read, sha
from physics_r8 import dest, before
from sheets import gold, ink, muted, openpng, sheet, teal, text

CROPS = {
    "water":        ("水杯 · 桌面焦散", 982, 824),
    "perfume_glass":("香水 · 瓶底与倒影", 754, 650),
    "ring":         ("钻戒 · 切面反射", 750, 87),
    "whisky":       ("威士忌 · 冰和酒液", 743, 339),
}


def panel():
    records = read(dest/"port-check.csv")
    chosen = {r["scene"]:r for r in read(before/"ported.csv") if r["w"]=="1920"}
    im,d = sheet(1872,1480)
    text(d,(42,24),"透射与焦散    /    物理 R8 回放",36,ink,True)
    text(d,(42,89),"1080p 原尺寸局部    ·    同一机位、种子和采样设置    ·    右栏只比较两版 Neo，亮点表示差异位置",23,muted)
    headers = (("Cycles 自适应",gold),("Neo   /   R7",ink),("Neo   /   R8",teal),("R8 与 R7 绝对差 × 120",muted))
    for j,(title,color) in enumerate(headers):
        text(d,(42+451*j,155),title,23,color,True)
    for i,(name,(caption,left,top)) in enumerate(CROPS.items()):
        film = chosen.get(name)
        if film:
            tag = film["tag"].replace("-r7scene-","-r8scene-")
            control = film["control"]
            state = "已入选"
        else:
            assert name=="whisky"
            tag = "studio.t.l.j.z.c.cross.thin-r8scene-512-10-42-1"
            control = "tier512"
            state = "复验帧，未计倍数"
        row, = [r for r in records if r["scene"]==name and r["w"]=="1920" and r["tag"]==tag]
        old, = json.loads((before/"product6/1920"/name/tag.replace("-r8scene-","-r7scene-")/"results.json").read_text())
        new, = json.loads((dest/"replay/1920"/name/tag/"results.json").read_text())
        a,b=Path(old["png"]),Path(new["png"])
        assert sha(a)==row["r7_sha"] and sha(b)==row["r8_sha"]
        cy=out/"glass/r6/product6/1920"/name/"cycles"/(control+".png")
        crop=(left,top,left+432,top+240)
        samples=[openpng(f).crop(crop) for f in (cy,a,b)]
        diff = np.abs(np.asarray(samples[1],np.int16)-np.asarray(samples[2],np.int16))
        assert diff.max()<=float(row["max_code"])+.001
        samples.append(Image.fromarray(np.minimum(255,120*diff).astype(np.uint8)))
        y=207+310*i
        text(d,(42,y),caption,22,ink,True)
        text(d,(493,y),f'Neo 上限 {new["spp"]}    /    {state}',20,muted)
        text(d,(944,y),f'全帧变化 {int(row["pixels_changed"]):,} 像素',20,muted)
        text(d,(1395,y),f'最大通道差 {float(row["max_code"]):.0f} / 255',20,teal)
        for j,src in enumerate(samples):
            im.paste(src,(42+j*451,y+40))
    text(d,(42,1440),"同一行的四个局部取自相同坐标。回放未参与速度排名。",19,muted)
    im.save(dest/"replay-crops.png")


if __name__=="__main__":
    panel()

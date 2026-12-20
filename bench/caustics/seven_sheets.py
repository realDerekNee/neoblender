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


if __name__=="__main__":
    water()
    queue()

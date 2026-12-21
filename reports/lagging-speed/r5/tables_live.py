"""Create Chinese same-seed timing and gate tables from audited rows."""
from pathlib import Path
import sys
import csv
from statistics import median

root = Path(sys.argv[1])
prefix = sys.argv[2] if len(sys.argv) > 2 else "matched"
def read(suffix):
    return list(csv.DictReader((root/(prefix+suffix+'.csv')).open()))
rows=read("")
crops=read("-boxes")
hist=read("-camera")
order=['365','2027','7919','1709','8867','3209']
def choose(arm):
    return sorted([r for r in rows if r["arm"]==arm],key=lambda r: order.index(r['seed']))
def n(r,k):return float(r[k])
arms=sorted(set(r["arm"] for r in rows))
def med(group,k):return median(n(r,k) for r in group)
def num(group,k):return sum(r[k]=="True" for r in group)
def count(group,k):return sum(int(r[k]) for r in group)
def pct(a,b,k):
    before,after=choose(a),choose(b)
    assert [(r["seed"],r["ticket"]) for r in before] == [(r["seed"],r["ticket"]) for r in after]
    return median(100*(n(v,k)/n(u,k)-1) for u,v in zip(before,after))
if prefix=='matched-cold':
    print("### 同种子双端缓存隔离\n")
    print("每个状态均为新进程单次完整渲染，三列分别是源码版、预编译版、Cycles。两种 Neo 使用相同的三个细节开关和单漫反射开关。每个顺序、每个引擎使用独立应用目录。保留应用缓存时反序执行。编译和加载列为两次库事件，均已计入首帧。全部单位为 ms。\n")
    print("| 顺序 | 种子 | 缓存 | 源码 | 预编译 | Cycles | 预编译减 Cycles | 源码编译 | 二进制加载 |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for a,b in zip(choose("A"),choose("B")):
        assert a['phase']==b['phase'] and a["seed"]==b["seed"]
        print(f'| {a["order"]} | {a["seed"]} |', '空' if a['phase']=='empty' else '保留', f'| {n(a,"neo_first"):.2f} | {n(b,"neo_first"):.2f} | {n(b,"cy_first"):.2f} | {n(b,"neo_first")-n(b,"cy_first"):+.2f} |',a["source"].replace(' ',' / '),'|',b["libs"].replace(' ',' / '),'|')
    print()
else:
    print("### 整帧墙钟和质量门\n")
    print("| 版本 | 首帧 ms | 热帧 ms | 出图帧 ms | 热帧快于 Cycles | 出图快于 Cycles | 整图 | 线性八框 | 显示十二框 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in arms:
        g=choose(a)
        hot=sum(n(r,"neo_hot")<=n(r,"cy_hot") for r in g)
        saved=sum(n(r,"neo_saved")<=n(r,"cy_saved") for r in g)
        print(f'| {a} | {med(g,"neo_first"):.2f} | {med(g,"neo_hot"):.2f} | {med(g,"neo_saved"):.2f} | {hot}/6 | {saved}/6 | {num(g,"whole")}/6 | {count(g,"linear8")}/48 | {count(g,"display12")}/72 |')
    print(f'| Cycles | {med(g,"cy_first"):.2f} | {med(g,"cy_hot"):.2f} | {med(g,"cy_saved"):.2f} | — | — | 校准 | 校准 | 校准 |\n')
    print("### 逐项热帧对照\n")
    print("取各颗种子相对同票前一版的变化率，再取中位数。负号代表耗时下降。阶段耗时只用于定位。逐字节核对线性颜色文件和相同显示转换导出的 PNG。\n")
    print("| 改动 | 整帧 | 追踪 | 降噪 | 线性相同 | PNG 相同 |")
    print("|---|---:|---:|---:|---:|---:|")
    for a,b in zip(arms,arms[1:]):
        eq=lambda k:sum(x[k]==y[k] for x,y in zip(choose(a),choose(b)))
        print(f'| {a} → {b} | {pct(a,b,"neo_hot"):+.2f}% | {pct(a,b,"trace_hot"):+.2f}% | {pct(a,b,"dn_hot"):+.2f}% | {eq("neo")}/6 | {eq("neo_png")}/6 |')
    print()
    for a in arms:
        print('### '+a+' 逐颗复核\n')
        print("| 种子 | 平均样本 | 噪声 % Neo / Cycles | 偏差 % | 最差通道 % | 线性八框 | RGB8 误差 | 投影 | 双门 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for z in choose(a):
            c=[r for r in crops if r["arm"]==a and r["seed"]==z["seed"]]
            print(f'| {z["seed"]} | {n(z,"spp"):.4f} | {n(z,"neo_noise"):.4f} / {n(z,"cy_noise"):.4f} | {n(z,"bias"):+.4f} | {n(z,"worst"):.4f} | {z["linear8"]}/8 | {num(c,"rmse_pass")}/12 | {num(c,"sharpness_pass")}/12 | {z["display12"]}/12 |')
        print()
print(f'[实际输出和时长]({prefix}.csv) · [每框的 RMSE 和投影]({prefix}-boxes.csv) · [每次实际分配]({prefix}-camera.csv)')

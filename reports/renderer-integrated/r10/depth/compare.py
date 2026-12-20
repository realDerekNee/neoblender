"""Triangulate active paths, null crossings and roulette deaths, never use probe times."""
from pathlib import Path
import json, csv
q=Path(__file__).resolve().parent
root=q.parent
def load(p):
    if not p.is_file():return None
    row=json.loads(p.read_text())
    assert row['diagnostic_only'] and row['spp']==32 and row['seed']==42
    assert row['path_limits']==[8,3,2,6,1,8] and row['applied_profile']=='scene'
    h=row['histogram']
    assert all(len(h[k])==32 for k in ['hop','depth','roulette','terminal'])
    assert h['hop'][0]==66355200 and sum(h['depth'])==sum(h['hop'])
    assert all(a>=b for a,b in zip(h['hop'],h['hop'][1:]))
    assert all(0<=r<=a for r,a in zip(h['roulette'],h['hop']))
    return h
a=load(root/'second-freeze/profile/classroom/cost_histogram.json')
b=load(root/'profile/classroom/cost_histogram.json')
c=load(q/'cycles.json')
if c: assert c['kernel']==[9,4,3,7,2,8,1,1]
labels=['Cycles','修复前','修复后']
cases=[c,a,b]
def n(x):return f'{x:,}' if x is not None else '—'
def frac(v,t):return f'{v/t:.5f}'
def total(h):return sum(h['hop'])
def rr(h):return sum(h['roulette'])
def rate(h):return total(h)/h['hop'][0]
def over(x,y):return 100*(x/y-1)
def format_stat(h):
    if not h:return ['—']*6
    return [n(total(h)),frac(total(h),h['hop'][0]),n(rr(h)),n(sum(h['terminal'])),n(sum(h['hop'][4:])),n(sum(h['hop'][9:]))]
lines=['# Classroom 每跳存活与轮盘','',
       '同一份文件、同一机位，1920 × 1080，32 样本，种子 42。每个计数器从 66,355,200 条相机路径开始。只统计主路径求交，含透明穿越和最后一次求交，不含阴影。每跳存活数是在发出这次查询时记录的。','']
if b and c:
    lines += [f'修复后每样本 {rate(b):.5f} 次查询，Cycles 为 {rate(c):.5f}，相差 {over(rate(b),rate(c)):+.2f}%。减去相机查询后两者相差 {over(rate(b)-1,rate(c)-1):+.2f}%。材质修复使 Neo 的查询数相对修复前变化 {over(rate(b),rate(a)):+.2f}%。这些计数不含材质求值、选灯、阴影或线程等待的时间。','']
else:lines+=['暂缺同档配对计数，不使用竞争或中断的探针。','']
lines+=['| 版本 | 查询总数 | 每样本 | 轮盘终止 | 带终止标记 | 第 4 跳起查询 | 第 9 跳起查询 |','|---|---:|---:|---:|---:|---:|---:|']
for name,h in zip(labels,cases):
    lines.append('| '+' | '.join([name]+format_stat(h))+' |')
lines+=['','## 每跳进入数量','',
        '| 跳号 | Cycles | 修复前 | 修复后 | 修复后减 Cycles | Cycles 轮盘终止 | 修复后轮盘终止 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
for i in range(32):
    if not any(h and h['hop'][i] for h in cases): break
    line=[i]+[h['hop'][i] if h else None for h in cases]
    line.extend([b['hop'][i]-c['hop'][i] if b and c else None,c['roulette'][i] if c else None,b['roulette'][i] if b else None])
    lines.append('| '+' | '.join(map(n,line))+' |')
lines+=['','## 上限如何生效','',
        '| 计数 | 文件 | Cycles 内核 | Neo 修复前最大值 | Neo 修复后最大值 |',
        '|---|---:|---:|---:|---:|']
for i,(key,lim) in enumerate(zip(['总数','光泽','漫反射','透射','体积','透明'],[8,3,2,6,1,8])):
    lines.append('| '+key+' | '+' | '.join(map(n,[lim,c['kernel'][i] if c else None,a['maxima'][i],b['maxima'][i] if b else None]))+' |')
lines+=['','Cycles 将前五项的上限在内核中加一，到达该值时设置终止标记。表面散射使用分别递增的总数、漫反射、光泽和透射计数，越过文件值后仍会查一次发光或环境，随后停止常规表面散射。漫反射计数为 3 不代表有第 3 次继续散射。透明事件另计，在第 8 次设置终止标记。体积由飞行采样前的深度条件限制，Classroom 没有体积命中，表中为零不能证明体积场景等价。','',
'### 俄罗斯轮盘','',
'文件的最小反弹与最小透明反弹均为 0。Cycles 的两个内核下限为 1，入射深度大于 1 时才启用轮盘。进入真实表面后重置透明段距离，穿过透明面后按透明深度判定。存活概率取吞吐量 RGB 绝对值最大分量的平方根，上限为 1，存活路径除以该概率。修复了准备场景对透明入射错误沿用普通深度的情况。两端采样序列不同，死亡数还受材质权重、终止标记、未命中比例影响，不能直接当作同一个概率。','',
'在 Cycles 的 intersect_closest 中，轮盘判定发生在材质求值之前，发光材质保留发光处理。Neo 常规表面在 sample_surface 和 build_closure 之后先判断 terminate_next，再做轮盘。由此两端的轮盘淘汰和终止标记可能重叠，不能将两列相加，也不能用淘汰数之差推算多追踪了多少条路径。','',
'### 复核','',
'修复前为 b41908ad，修复后为 d6c289c2。两者之间只拆开了材质和射线可见性字段。计数使用独立进程，不参加速度计算。Neo 在 path_step 入口按 1024 个分片累加。Cycles 使用本机 Blender 5.3 内核源码的私有副本，在 intersect_closest 和轮盘淘汰分支向独立 AOV 写计数，按 128 像素分条，检查内核参数、哨兵 123、样本总数和两组直方图。用于计时的 Cycles 独立启动，使用原装内核。','',
'[逐跳和按真实反弹深度分组](counts.csv) · [材质对应](aliases.csv) · [插桩脚本](build.py) · [原始内核摘要](source.sha256) · [核验代码](cycles_counts.py) · [Neo 原始计数](../profile/classroom/cost_histogram.json) · [Cycles 原始计数](cycles.json)']
(q/'REPORT.md').write_text('\n'.join(lines)+'\n')

"""From verified CSV, update the human-readable cross-check of every timed arm."""
import csv,json,sys,itertools,statistics as st
from pathlib import Path
R=Path(sys.argv[1])
def read(name):
    with (R/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def median(rows,k):
    m=[float(r[k]) for r in rows if r[k]!='']
    return f'{st.median(m):.2f}' if m else '—'
def fm(x):return f'{float(x):+.2f}%'
names=dict(h='手机',c='Classroom',s='音箱',w='水景',p='香水小图')
out=['# R3 同票对照明细','','按票列出所有版本。单位为毫秒。每个进程包含一帧冷启动和后续完整的热帧。追踪、降噪各取自身中位数，仅作诊断。命中数只在启用记录的复用版本上可见，计数包括首帧未命中。先导版本缺少计数时用横线表示。噪声、偏差和通道列均为百分比，在同版本所有计时输出中分别取最坏值。香水列只代表小图。水景用分段提交的保守 Cycles 对照，详见[计时方法](METHOD.md)。']
pairs=read('pairs')
def md(row):out.append('| '+' | '.join(map(str,row))+' |')
for ticket,rows in itertools.groupby(read('frames'),lambda r:r['ticket']):
    rows=list(rows)
    group=rows[0]
    batch=group['batch']
    code=group['code']
    out+=['','## '+names[code]+' · '+batch+' · '+ticket,'']
    md(['版本','程序','冷帧','热帧','追踪','降噪','命中 / 未命中','最大噪声','绝对偏差','最差通道','整图'])
    out+=['|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for a,g in itertools.groupby(rows,lambda r:r['arm']):
        g=list(g)
        h,m=[sum(int(x[k]) for x in g) for k in ['guide_hits','guide_misses']]
        md([a,g[0]['program'],*[median(g,k) for k in ['first_ms','wall_ms','trace_ms','denoise_ms']],
            f'{h} / {m}' if h+m else '—',*[format(max(abs(float(r[k])) for r in g),'.4f') for k in ['noise_pct','bias_pct','worst_pct']],
            '对照' if a=='Cycles' else '通过' if all(r['passes']=='True' for r in g) else '未过'])
    out+=['']
    md(['左 → 右','配对中位数','正序','反序','右侧胜','单独追踪','单独降噪','成图哈希相同'])
    out+=['|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in pairs:
        if r['ticket']!=ticket:continue
        md([' → '.join(r['arms']),*[fm(r['warm_ms_'+k+'_pct']) for k in ['median','forward','reverse']],
            r['warm_ms_wins']+'/'+r['count'],fm(r['trace_ms_median_pct']),fm(r['denoise_ms_median_pct']),r['same']+'/'+r['count']])
    out+=['','各种子两种顺序中的较高噪声如下，最后一列为同票 Cycles。','']
    arms=sorted({r['arm'] for r in rows if r['arm']!='Cycles'})
    md(['种子',*arms,'Cycles'])
    out.append('|---|'+'---:|'*(len(arms)+1))
    for seed in sorted({int(r['seed']) for r in rows if r['arm']!='Cycles'}):
        md([seed,*[format(max(float(r['noise_pct']) for r in rows if r['arm']==a and (a=='Cycles' or int(r['seed'])==seed)),'.5f') for a in arms+['Cycles']]])
(R/'PAIRS.md').write_text('\n'.join(out)+'\n')
print('summarized',len(pairs))

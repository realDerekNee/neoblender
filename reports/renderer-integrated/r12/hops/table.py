"""Produce separate, unscaled stage measurements for the two renderer back ends."""
from pathlib import Path
import json,csv
d=Path(__file__).resolve().parent
def read(f):
    return list(csv.DictReader(f.open())) if f.is_file() else []
def f(x):
    x=float(x)
    return f'{x:.3f}' if abs(x)>.00049 else '0.000'
def pair(r,k):
    val=float(r[k+'_ms'])
    # A signed difference crossing zero cannot identify a positive stage cost.
    unstable=float(r[k+'_lo'])<=0<=float(r[k+'_hi']) and float(r[k+'_hi'])>float(r[k+'_lo'])
    return f(val)+(' †' if unstable else '')
def line(*v):return '| '+' | '.join(map(str,v))+' |'
doc=['# Monster 和香水的逐跳成本','',
     '正式帧与逐跳诊断分开记录。下表按 GPU 毫秒计，保持场景的原始尺寸和传输参数。逐跳探针降低了每像素样本数，表中的任何数值都不乘回交付样本数。','']
details=read(d/'hops.csv');totals=read(d/'totals.csv')
for name,title in [('Monster','Monster'),('Perfume','香水')]:
    doc += ['## '+title,'']
    t=[r for r in details if r['scene']==name]
    if not t:
        doc+=['尚无有效的逐跳记录，留空。',''];continue
    doc+=['Monster 采用融合内核，1080 × 1080，种子 42。先用冻结版直方图计数，再用同种子的前缀测量。每跳依次在求交前、命中后、不查阴影的着色后和完整着色后截断，求相邻时间差。材质列含采光、闭包求值、路径更新和除阴影外的剩余工作。初始化含公共开销。透明穿越也算一次查询。' if name=='Monster' else
          '香水采用分阶段内核，1280 × 720，种子 365。读取各阶段命令缓冲区的 GPU 起止时间，舍弃首帧。求交包含精确求交，材质包含采光和路径更新。队列列包含初始化、整理和转发。阶段号按 GPU 调度顺序记录，透明穿越可能与光学反弹深度不同。','',
          f"每像素 {t[0]['spp']} 样本，{t[0]['n']} 轮。分项取各轮的中位数，合计取每轮合计的中位数，故列相加可能有差异。",'',
          line('查询序号','存活路径','求交','材质及更新','阴影','队列或初始化','合计'),'|---|---:|---:|---:|---:|---:|---:|']
    for row in t+[v for v in totals if v['scene']==name and v['hop'] in ('full','indirect','tail')]:
        lab={'-1':'初始化','0':'0 主射线','full':'全部','indirect':'1 起','tail':'4 起'}.get(row['hop'],row['hop'])
        doc.append(line(lab,format(int(row['paths']),',') if row['paths'] else '—',*(pair(row,k) for k in ['hit','shade','shadow','queue','total'])))
    doc+=['']
    allrow=next(r for r in totals if r['scene']==name and r['hop']=='full')
    for key,label in [('hit','求交'),('shade','材质及更新'),('shadow','阴影')]:
        doc.append(f"- {label}各轮合计范围为 {f(allrow[key+'_lo'])} 至 {f(allrow[key+'_hi'])} ms，中位绝对偏差为 {f(allrow[key+'_mad'])} ms。")
    doc+=['']
doc+=['† 表示各轮结果跨过零。融合内核的前缀差会受到调度噪声和控制流变化影响，小值可为负，不能据此给尾部各跳排序。未取绝对值、截零或把差额摊到其他列。','',
      '复核可用[逐轮数据](hops/samples.csv)、[逐跳统计](hops/hops.csv)、[范围与偏差](hops/totals.csv)、[探针改动](hop-probe.patch)、[诊断程序哈希](hops/examples.sha256)和[汇总脚本](hops/score.py)。正式计时只运行[冻结版程序](executables.sha256)。']
(d.parent/'HOPS.md').write_text('\n'.join(doc)+'\n')

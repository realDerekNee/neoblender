"""Summarise conditional changes in measured warm trace time. Never an input to summary.py."""
import hashlib,csv,json,statistics,sys
from pathlib import Path
sys.path.insert(0,'bench/integrated')
from scene_profile import from_file, require_saved

out=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text())
def hot(r,key='trace_ms'): return statistics.median(r[key][1:])
rows=[]
lines=['# Classroom 和 Monster 的材质、阴影与反弹成本','',
'Apple M4 Pro，同版二进制，1080 行，32 样本，种子 42，逐场景读取 .blend 保存档。每档独立进程跑三次，舍首帧，取后两次追踪时间的中位数。百分比的分母是完整帧的路径追踪耗时，降噪与装载不在分母内。','',
'| 场景 | 整帧 ms | 追踪 ms | 首次求交与基础开销 | 首次材质与选灯 | 后续反弹 | 阴影可见性 | 降噪 ms |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for scene in ['classroom','monster']:
    src=out/'production'/scene
    d=out/'profile'/scene
    files=[d/f'cost_{s}.json' for s in ('hit','primary','paths')]+[src/'neo_32.json']
    if not (files[-1].exists() and (src/'cycles_32.json').exists()):
        lines.append(f'| {scene.title()} | — | — | — | — | — | — | — |')
        continue
    ctrl=read(src/'cycles_32.json')
    variants=[read(p) if p.exists() else None for p in files]
    for r in variants:
        if r is None: continue
        require_saved(from_file(out,scene),ctrl,r)
        assert r['spp']==32 and r['height']==1080 and r['device']=='metal' and r['seeds']==[42]*3
        assert len(r['trace_ms'])==3 and r['light_sampling']==variants[-1]['light_sampling']
    hashes=[r['png_sha256'] for r in variants[:-1] if r]+[hashlib.sha256(files[-1].with_suffix(".png").read_bytes()).hexdigest()]
    assert len(set(hashes)) == len(hashes)
    hit,primary,paths,full=[hot(v) if v else None for v in variants]
    frame,den=hot(variants[-1],'ms'),hot(variants[-1],'denoise_ms')
    def delta(a,b): return a-b if a is not None and b is not None else None
    values=[hit,delta(primary,hit),delta(paths,primary),delta(full,paths)]
    row=dict(scene=scene,frame_ms=frame,denoise_ms=den,trace_ms=full,primary_cumulative_ms=primary,paths_cumulative_ms=paths)
    formatted=[]
    for name,value in zip(['hit','material_direct','bounce','shadow'],values):
        row[name+'_ms']=value
        if value is None:
            row[name+'_pct']=None
            formatted.append('未拆出')
            continue
        row[name+'_pct']=100*value/full
        formatted.append(f'{value:.1f} ms · {100*value/full:.1f}%')
    row['unresolved_ms']=full-sum(x for x in values if x is not None)
    row['unresolved_pct']=100*row['unresolved_ms']/full
    rows.append(row)
    lines.append(f'| [{scene.title()}](production/{scene}/neo_32.json) | {frame:.1f} | {full:.1f} | '+ ' | '.join(formatted)+f' | {den:.1f} |')
lines.extend(['','未拆出表示缺少通过竞争检查的相邻两档。空白表示没有完整配对，均不按零处理。'])
for r in rows:
    if r['unresolved_ms']>0.001:
        lines.append(f"\n{r['scene'].title()} 尚未拆开的部分合计 {r['unresolved_ms']:.1f} ms，占追踪的 {r['unresolved_pct']:.1f}%。")
    else:
        groups={'首次材质与选灯':'material_direct','后续反弹':'bounce','阴影可见性':'shadow'}
        label,key=max(groups.items(),key=lambda v:r[v[1]+'_ms'])
        lines.append(f"\n{r['scene'].title()} 三项中增量最大的是{label}，占追踪的 {r[key+'_pct']:.1f}%。")
lines.extend(['','## 读法','',
'使用同一输入和采样设置，保持光源提议、相机、光泽深度与纹理一致。诊断不进入质量评分或正式耗时。正常全路径帧作为 full 档，跟 hit、primary、paths 在同一张 FIFO 票内执行。联合预滤独立列出，不混入追踪差分。仅正常执行所有阶段的渲染可以进入基准。遇到 GPU 重置时的停止开关不改变这里的融合路径。','',
'1. hit 保留主光线和首次求交，写回命中坐标与距离，包含固定调度与输出开销。',
'2. primary 再执行首次表面处理，含材质纹理、BSDF、直接选灯与续射准备，关闭阴影查询。减去 hit 得首次材质与选灯的增量。',
'3. paths 开启后续反弹，仍跳过阴影透射查询。减去 primary 得继续追踪产生的求交、后续材质与灯光工作。',
'4. 完整帧恢复所有阴影透射查询。减去 paths 得跨全部反弹的阴影增量。','',
'这些差值取决于上述启用顺序。编译优化、缓存和 GPU 并发可能随分支变化，后续材质已算入反弹列。不能把差值解释为独立函数的绝对耗时，也不能据此预测关掉某一项后的等质速度。','',
'[精确毫秒与占比](costs.csv) · [完整档位与对照](production-timing.csv) · [诊断启动脚本](replay/real10.py) · [制表脚本](costs.py)'])
lines.extend(['','## 逐档测全的历史记录','',
'下表只供真实场景与内核线定位工作量。每行四档来自同一版本、同一场景、同一张票。行间版本不同，不能用于当前冻结版出分。','',
'| 场景与版本 | 首次求交 | 材质与选灯 | 阴影 | 后续反弹 | 总追踪 |',
'|---|---:|---:|---:|---:|---:|',
'| [Classroom R9 4e38711e](../r9/costs.csv) | 229.0 ms · 4.6% | 836.0 ms · 16.8% | 431.9 ms · 8.7% | 3486.1 ms · 70.0% | 4983.1 ms |',
'| [Monster R10 6c45d25b](first-freeze/costs.csv) | 123.1 ms · 3.3% | 712.5 ms · 19.2% | 139.8 ms · 3.8% | 2734.9 ms · 73.7% | 3710.3 ms |',
'','第二次冻结时 Classroom 的独立 primary 诊断触发了 Metal Hang，后续停用。当前冻结的整帧追踪与降噪均单独计时。之前的 70% 不代入新版本。','',
'## 修复版满幅降噪对照','',
'| 同一张 Classroom 票 | 热态追踪 ms | 热态降噪 ms | 热态整帧 ms |',
'|---|---:|---:|---:|',
'| [标准](production/classroom/neo_32.json) | 5331.77 | 460.41 | 5807.73 |',
'| [联合预滤](production/classroom/neo_32joint.json) | 5327.04 | 175.63 | 5518.50 |',
'| [Cycles GPU 32](production/classroom/cycles_32.json) | 未拆 | 未拆 | 3667.38 |',
'','联合预滤节省 284.78 ms 降噪时间，整帧少 289.22 ms。追踪占联合预滤整帧的 96.5%。[修复后的主路径长度](depth/REPORT.md)已经与 Cycles 接近。以上只比较计时，等质验收见[总表](REPORT.md)。'])
if rows:
    with (out/'costs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
lines.extend(['', '## 原文件的 Cycles 设置', '',
'依次列出直接限幅、间接限幅与光泽过滤，反弹顺序为总数、光泽、漫反射、透射、体积、透明。', ''])
for scene in ('classroom','monster'):
    from scene_profile import settings
    c,b=settings(from_file(out,scene))
    lines.append(f"- {scene.title()}　{', '.join(f'{v:g}' for v in c)}　／　{', '.join(map(str,b))}")
lines.extend(['','## 复核用热帧','', '| 场景 | 档位 | 第 2 帧 ms | 第 3 帧 ms | 两帧差值 / 均值 |','|---|---|---:|---:|---:|'])
for scene in ('classroom','monster'):
    for stage in ('hit','primary','paths','full'):
        p=out/'production'/scene/'neo_32.json' if stage=='full' else out/'profile'/scene/f'cost_{stage}.json'
        if not p.exists():continue
        a,b=read(p)['trace_ms'][1:]
        lines.append(f'| {scene.title()} | [{stage}]({p.relative_to(out)}) | {a:.2f} | {b:.2f} | {200*abs(a-b)/(a+b):.2f}% |')
(out/'COSTS.md').write_text('\n'.join(lines)+'\n')

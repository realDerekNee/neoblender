"""Summarise conditional changes in measured warm trace time. Never an input to summary.py."""
import hashlib,csv,json,statistics,sys
from pathlib import Path
sys.path.insert(0,'bench/production')
from score import require_audit_pair

out=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text())
def hot(r,key='trace_ms'): return statistics.median(r[key][1:])
rows=[]
lines=['# Classroom 和 Monster 的材质、阴影与反弹成本','',
'Apple M4 Pro，同版二进制，1080 行，32 样本，种子 42，audit 档。每档独立进程跑三次，舍首帧，取后两次追踪时间的中位数。百分比的分母是完整帧的路径追踪耗时，降噪与装载不在分母内。','',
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
        require_audit_pair(ctrl,r)
        assert r['spp']==32 and r['height']==1080 and r['device']=='metal' and r['seeds']==[42]*3
        assert len(r['trace_ms'])==3 and r['light_sampling']==variants[-1]['light_sampling']
    hashes=[r['png_sha256'] for r in variants[:-1] if r]+[hashlib.sha256((src/"neo_32.png").read_bytes()).hexdigest()]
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
    lines.append(f'| [{scene.title()}](profile/{scene}/cost_hit.json) | {frame:.1f} | {full:.1f} | '+ ' | '.join(formatted)+f' | {den:.1f} |')
lines.extend(['','未拆出表示缺少通过竞争检查的相邻两档。空白表示没有完整配对，均不按零处理。'])
for r in rows:
    if r['unresolved_ms']>0.001:
        lines.append(f"\n{r['scene'].title()} 尚未拆开的部分合计 {r['unresolved_ms']:.1f} ms，占追踪的 {r['unresolved_pct']:.1f}%。")
    else:
        groups={'首次材质与选灯':'material_direct','后续反弹':'bounce','阴影可见性':'shadow'}
        label,key=max(groups.items(),key=lambda v:r[v[1]+'_ms'])
        lines.append(f"\n{r['scene'].title()} 三项中增量最大的是{label}，占追踪的 {r[key+'_pct']:.1f}%。")
lines.extend(['','## 读法','',
'使用同一输入和采样设置，保持光源提议、相机、光泽深度与纹理一致。三次诊断都不进质量评分或正式耗时。仅正常执行所有阶段的渲染可以进入基准。遇到 GPU 重置时的停止开关不改变这里的融合路径。','',
'1. hit 保留主光线和首次求交，写回命中坐标与距离，包含固定调度与输出开销。',
'2. primary 再执行首次表面处理，含材质纹理、BSDF、直接选灯与续射准备，关闭阴影查询。减去 hit 得首次材质与选灯的增量。',
'3. paths 开启后续反弹，仍跳过阴影透射查询。减去 primary 得继续追踪产生的求交、后续材质与灯光工作。',
'4. 完整帧恢复所有阴影透射查询。减去 paths 得跨全部反弹的阴影增量。','',
'这些差值取决于上述启用顺序。编译优化、缓存和 GPU 并发可能随分支变化，后续材质已算入反弹列。不能把差值解释为独立函数的绝对耗时，也不能据此预测关掉某一项后的等质速度。','',
'[精确毫秒与占比](costs.csv) · [完整档位与对照](production-timing.csv) · [诊断启动脚本](replay/profile8.py) · [制表脚本](costs.py)'])
if rows:
    with (out/'costs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
(out/'COSTS.md').write_text('\n'.join(lines)+'\n')
before=out.parent/'r7'/'production-timing.csv'
if before.exists():
    with before.open() as f: old={r['scene']:r for r in csv.DictReader(f) if r['trial']=='neo_32'}
    with (out/'COSTS.md').open('a') as f:
        print('\n## 上轮基线单列\n',file=f)
        print('下表来自 [R7 的 32 样本实测](../r7/production-timing.csv)。R7 缺分阶段探针，不能从总追踪时长反算三项，也不能用上轮的某一段拼成本轮结果。\n',file=f)
        print('| R7 | 有效深度 | 整帧 ms | 追踪 ms | 追踪占整帧 | 降噪 ms |',file=f)
        print('|---|---|---:|---:|---:|---:|',file=f)
        for key in ['classroom','monster']:
            r=old[key]
            total,trace,dn=[1000*float(r[k]) for k in ('hot_s','trace_s','denoise_s')]
            print(f"| {key.title()} | {r['depth']} | {total:.1f} | {trace:.1f} | {trace/total:.1%} | {dn:.1f} |",file=f)
with (out/'COSTS.md').open('a') as f:
    print('\n## 缺测原因与交接\n',file=f)
    print('本轮 Classroom 的材质试验被外部 CPU 负载污染，已剔除，补测未取得锁。Monster 未通过计时前进程检查。在这两项拿到可信的相邻档前，不能分配材质、阴影与反弹比例。详见[异常记录](INCIDENT.md)。\n',file=f)
    print('建议真实场景线保留 audit、原场景深度和原有光源提议，内核线保留首次求交、首次表面、全部反弹无阴影和完整帧四档。对同一探针在一次持锁内跑完全部档位，重新核验后两帧是否稳定。R6 会改变光泽成本，需重新采全组。',file=f)

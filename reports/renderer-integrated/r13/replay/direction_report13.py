"""Verify matched Metal A/B rows against one reference, without admitting alternate timings."""
import json, csv, statistics, re
import lane13 as l, proof13 as p, equal_noise as e
import numpy as np
from pathlib import Path
from frozen13 import verify
verify()
d=l.o/'directional'
g=d/'gate'
report=['# 方向性补丁的 GPU 对拍','',
'两种程序在同一张 FIFO 票内换序。候选只改变 Metal 的 exit_layer 保护。CPU 合成输入、物理检查和实际场景分别记录。候选时间不能写入 R13 或定稿成绩。','']
gates={}
for dev in ['cpu','metal']:
    for profile in ['product','physics']:
        for check,n in [('common',45),('needle',6)]:
            tag=f'{dev}-{profile}-{check}'
            file=g/(tag+'.csv')
            if file.exists():
                records=list(csv.DictReader(file.open()))
                assert len(set(r['check'] for r in records))==len(records)==n
                cnt=sum(r['passed']=='True' for r in records)
                report.append(f'- [{tag}](gate/{tag}.csv) {cnt}/{n}')
                gates[tag]=cnt==n
report+=['','候选物理检查 '+('全部通过。' if len(gates)==8 and all(gates.values()) else '未全部通过或证据未齐。'),'']
for action,s in [('direction','phone_dark'),('glasslook','perfume_glass')]:
    a=p.lease(action)
    if not a or not a['exclusive'] or not any(x.endswith(f' RETURN {action} 0') for x in (l.o/'queue.log').read_text().splitlines()):continue
    baseline=l.o/'stills'/(s+'-next')
    candidate=d/s
    common=l.reference(s)/'common.npy'
    cy=l.read(baseline/'cycles/record.json')
    p.verify_job(baseline/'cycles',a)
    p.confirm(s,cy,common,a)
    ref=e.load(common)
    p.replay(cy,baseline/'cycles'/f"{s}_{cy['cap']}spp.f32",ref)
    rows=[]
    for name in sorted(candidate.glob('*/record.json')):
        left=baseline/name.parent.name
        right=name.parent
        before,after=map(l.read,(left/'record.json',right/'record.json'))
        assert before['tag']==after['tag'] and before['seed']==after['seed'] and before['flags']==after['flags']
        spec=before['tag']
        for f,r,sha,bin in [(left,before,l.head,l.binary),(right,after,l.head+'+directional',l.root/'.integrate/directional13/gpu_bench')]:
            req=l.read(f/'request.json')
            msg=(f/'run.log').read_text()
            assert r['head']==req['head']==sha and r['owner']==req['owner']==a['owner'] and r['clean'] and req['exclusive_preflight']
            assert req['flags']==r['flags'] and req['program']==l.digest(bin) and Path(req['command'][0])==bin
            assert req['command'][2]==str(l.report/'round1/scenes'/(s+'.nb'))
            assert r['input']==l.digest(req['command'][2])
            assert ' lock '+a['owner']+' ' in msg and ' end '+a['owner']+' 0' in msg
            assert not re.search('(?mi)^DISCARD|kIOGPU|GPU Hang|MTLCommandBufferError|CPU fallback|Metal retry',msg)
            assert r['reference']==cy['reference'] and r['display']==l.digest(r['row']['png'])
            t=r['row']
            assert t['device']=='metal' and t['steps']['seed']==r['seed'] and t['spp']==r['cap']
            assert len(t['steps']['ms'])==3 and min(t['steps']['ms'])>0 and t['warm_ms']==statistics.median(t['steps']['ms'])
            if spec!='control':l.require_effective(msg,l.from_file(l.o,s))
            p.replay(r,f/f"{s}_{r['cap']}spp.f32",ref)
        rec=dict(scene=s,lease=a['owner'],model=spec,cap=before['cap'],seed=before['seed'],cy_noise=cy['linear']['noise_pct'])
        for kind,item in [('original',before),('candidate',after)]:
            rec.update({kind+'_'+k:item['row'][k] for k in ['warm_ms','trace_ms','denoise_ms','avg_spp']})
            rec.update({kind+'_'+k:item['linear'][k] for k in ['noise_pct','bias_pct','worst_pct']})
            rec[kind+'_numeric']=e.passes(item['linear'],cy['linear'])
        rec['identical_linear']=before['raw']==after['raw']
        rec['identical_display']=before['display']==after['display']
        rows.append(rec)
    p.dump('directional/'+s+'.csv',rows)
    report+=['## '+s,'',f"同票 {a['owner']}。Cycles 噪声 {cy['linear']['noise_pct']:.4f}%。[逐种子证据]({s}.csv)。",'',
    '| 模型 | 种子 | 原版 → 修补 ms | 追踪 ms | 噪声 % | 整图偏差 % | 线性一致 |',
    '|---|---:|---:|---:|---:|---:|---|']
    for row in rows:
        values=[f"{row['original_'+k]:.4f} → {row['candidate_'+k]:.4f}" for k in ('warm_ms','trace_ms','noise_pct','bias_pct')]
        report.append('| '+' | '.join([row['model'],str(row['seed']),*values,'是' if row['identical_linear'] else '否'])+' |')
    primary=[r for r in rows if r['model']!='control']
    assert sorted(r['seed'] for r in primary)==[365,2027,7919]
    before,after=[statistics.median(row[k+'_warm_ms'] for row in primary) for k in ('original','candidate')]
    report+=['',f'三种子整帧中位数 {before:.2f} → {after:.2f} ms，变化 {100*(after/before-1):+.2f}%。未过数值检查的种子有 '+str(sum(not row['candidate_numeric'] for row in primary))+' 颗。','']
report+=['## 处理','','本次对照只覆盖实际有成对回执的项目。未满足全部十项的逐场不退条件之前，不改变冻结版。严格档对照用于隔离行为，不能用于定稿。']
(d/'GPU.md').write_text('\n'.join(report)+'\n')
print('\n'.join(report[-7:]))

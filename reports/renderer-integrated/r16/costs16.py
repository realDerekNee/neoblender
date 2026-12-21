"""Append neither failed timing data nor control changes to the five-scene matched panel."""
from receipts16 import *
from statistics import median
def rows(file):
    with (r/(file+'.csv')).open() as f:return list(csv.DictReader(f))
files=rows('still-seeds')
gates=rows('still-gates')
jobs=rows('jobs')
layers=['phone','speaker','classroom','junk','water']
changes=[]
lines=[
'# 逐笔实测成本',
'',
'差额为该候选的热帧减去直接父版的热帧，单位为毫秒。正值表示耗时增加。每列使用同一张有效票里的相邻实测。星号表示增加超过父子两版各自热帧极差中的较大值。纠偏可接受有证据的速度成本，仍须核对全套画质。焦散本轮全部没有达到噪声门。其他五景缺少有效配对，见[完整矩阵](matrix.csv)。',
'',
'|候选|父版|手机|音箱|Classroom|Junk Shop|焦散|',
'|---|---|---:|---:|---:|---:|---:|']
for name,parent in parents.items():
    row=[name,parent]
    for k in layers:
        a,=[z for z in gates if z['stage']==name and z['scene']==k]
        z,=[z for z in gates if z['stage']==parent and z['scene']==k]
        assert a['parent']==parent and a['cy_ms']==z['cy_ms']
        before,after=([x for x in files if x['scene']==k and x['stage']==s] for s in [parent,name])
        assert len({(x['ref_sha'],x['engine'],x['owner']) for x in before+after})==1
        assert [x['seed'] for x in before]==[x['seed'] for x in after]
        app=after[0]['engine']
        sign=[read(r/'builds'/(n+'.json'))['sha256'][app] for n in [parent,name]]
        for s,b in zip([parent,name],sign):
            assert any(x['app']==app and x['exe_sha']==b and x['tree']==trees[s] and x['ticket']==k for x in jobs)
        def delta(column):
            if not before[0][column]:return ''
            return median(float(x[column]) for x in after)-median(float(x[column]) for x in before)
        rec=dict(stage=name,parent=parent,scene=k,delta_ms=float(a['delta_ms']),
            larger_hot_span=max(float(a['hot_span']),float(z['hot_span'])),slow=a['slow'],
            engine=app,same_engine=sign[0]==sign[1],identical_frames=all(i['frame_sha']==j['frame_sha'] for i,j in zip(before,after)),
            trace_delta_ms=delta('trace'),denoise_delta_ms=delta('denoise'),
            noise_delta_pp=float(a['noise'])-float(z['noise']),bias_delta_pp=float(a['bias'])-float(z['bias']),
            channel_delta_pp=float(a['channel'])-float(z['channel']),passed=a['n'],seeds=a['seeds'])
        changes.append(rec)
        row.append(f"{rec['delta_ms']:+.2f}"+('＊' if a['slow']=='1' else ''))
    lines.append('|'+'|'.join(row)+'|')
assert len(changes)==75
table(changes,r/'costs.csv')
items=[v for v in changes if v['slow']=='1']
unchanged=[v for v in items if v['same_engine']]
lines+=['',
f'75 组父子对照中有 {len(items)} 组触发耗时警报。其中 {len(unchanged)} 组的渲染可执行文件内容完全相同。即使热帧极差很小，同一程序在不同时间测量仍可能漂移。一次警报不能直接归因到算法，暂不启用的决定不变。',
'',
'|有耗时警报且渲染程序相同的组|项目|多用 ms|光线追踪差额 ms|',
'|---|---|---:|---:|']
for z in unchanged:
    lines.append(f"|{z['stage']}|{z['scene']}|{z['delta_ms']:+.2f}|{z['trace_delta_ms']:+.2f}|")
lines+=['','程序内容相同只指对应的 GPU 渲染可执行文件。导出器、源工程快照和运行顺序需要独立核对。下一轮优先以 A、B、B、A 的顺序复查触发警报的组合，在相同控制下交替计时，避免把顺序效应当作补丁成本。既有门槛不变。',
'', '各项实测分解、每颗种子的帧摘要一致性及偏差变化见 [costs.csv](costs.csv)。各计时分项分别取中位数，不能相加代替端到端耗时。']
(r/'COSTS.md').write_text('\n'.join(lines)+'\n')
print('Matched comparisons',len(changes),'alarms',len(items),'same engine alarms',len(unchanged))

handoff={}
for name,tree in trees.items():
    f=r/'junk'/name
    for key in ('trace','post'):job(f/key,q['junk']['owner'],tree)
    raw=read(f/'trace/result.json')['result']
    post=read(f/'post/result.json')['result']['rows']
    recorded=read(f/'quality.json')['pair']['ms']
    sums=[]
    for i in (1,2):
        pack=[raw['ms'][i],raw['handoff_ms'][i],post[i]['ms']]
        assert abs(sum(pack)-recorded[i])<1e-6
        sums.append(pack)
    vals=[median(v) for v in zip(*sums)]
    which=read(f/'export.json')
    handoff[name]=dict(stage=name,tree=tree,trace_ms=vals[0],handoff_ms=vals[1],post_ms=vals[2],
            total_ms=median(recorded[1:]),export_from=which['from_stage'],export_sha=which['exporter'],
            controls=which['controls'],frame=post[2]['sha'])
table(list(handoff.values()),r/'junk-phases.csv')
lines+=['','## Junk Shop 的相同程序复查','',
'每版取两张热帧。实例计时包含追踪、像素数据交接及后处理。下表只列渲染程序相同且总时间触发警报的四组。前三列时间均为候选减父版，单位为毫秒。','',
'|候选|追踪|交接|后处理|同一份导出|输出摘要相同|','|---|---:|---:|---:|---|---|']
for c in unchanged:
    assert c['scene']=='junk'
    a,b=handoff[c['stage']],handoff[c['parent']]
    times=[a[k]-b[k] for k in ['trace_ms','handoff_ms','post_ms']]
    assert abs(sum(times)-c['delta_ms'])<1e-5
    shared=all(a[k]==b[k] for k in ('controls','export_sha','export_from'))
    lines.append('|'+'|'.join([a['stage']]+[f'{x:+.2f}' for x in times]+['是' if shared else '否','是' if a['frame']==b['frame'] else '否'])+'|')
lines+=['','[逐版记录](junk-phases.csv)含原始三段耗时、导出来源和帧摘要。该分解可以定位变化所处阶段，不能据此断定具体驱动或磁盘故障。']
(r/'COSTS.md').write_text('\n'.join(lines)+'\n')

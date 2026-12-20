"""Produce report tables without ever aggregating incomplete evidence."""
from pathlib import Path
from statistics import median
from datetime import datetime
import csv,json,sys
import equal_noise as e
import lane13 as l
import frozen13
from proof13 import dump

d=l.o
frozen13.verify()
def read(file,default=None):
    p=d/file
    return l.read(p) if p.is_file() else default
names=dict(zip(e.SUITE,['手机','香水','音箱','Classroom','Monster','体积','焦散','六秒手机片','Spring','Junk Shop'],strict=True))
labels={k:k for k in e.SUITE}
labels.update(phone_dark='optical',perfume_glass='perfume',speaker_light='speakerfinal' if (d/'batch-speakerfinal.log').exists() else 'speaker')
ref={'phone_dark':'8192','perfume_glass':'8192','speaker_light':'8192','monster':'512','classroom':'512',
     'spring':'2 × 128','junk':'2 × 128','water':'4 × 2048','volume':'8 × 256','film':'256 / 帧'}
if (d/'batch-junkplain.log').exists():labels['junk']='junkplain'
labels['classroom']='classroomfull'
if (d/'batch-monsterfull.log').exists():labels['monster']='monsterfull'
if (d/'lease-direction.json').exists():labels['phone_dark']='direction'
if (d/'lease-phonefine.json').exists():labels['phone_dark']='phonefine'
select=read('verified.json',{})
errors=read('verification-errors.json',{})
manual=read('observations.json',{})
physical=True
for side in ['cpu','metal']:
    for mode in ['product','physics']:
        for kind,n in [('common',45),('needle',6)]:
            with (d/f'post-r8/{side}-{mode}-{kind}.csv').open() as f:tests=list(csv.DictReader(f))
            physical &= len(tests)==n and len(set(t['check'] for t in tests))==n and all(t['passed']=='True' for t in tests)
assert l.read(d/'post-r8/receipt.json')['head']==l.head
blender=read('saved-controls.json')['phone_dark']['blender']
common=dict(machine='Mac mini M4 Pro 20 GPU 64 GiB',head=l.head,blender=blender+' 02f0899d78e3',physical=physical)
jobs={}
for line in (d/'queue.log').read_text().splitlines():
    date,ev,label,*tail=line.split(' PST ')[1].split()
    key=datetime.strptime(line.split(' PST ')[0]+' '+date,'%a %b %d %H:%M:%S %Y')
    r=jobs.setdefault(label,dict(label=label,request=None,owner=None,take=None,end=None,wait_s=None,hold_s=None,status=None))
    if ev=='REQUEST':r['request']=key
    if ev=='TAKE':
        r.update(take=key,owner=tail[0],wait_s=int((key-r['request']).total_seconds()))
    if ev=='END':
        assert r['owner']==tail[0]
        r.update(end=key,hold_s=int((key-r['take']).total_seconds()))
        assert 0<r['hold_s']<570
    if ev=='RETURN':r['status']=int(tail[0])
dump('tickets.csv',list(jobs.values()))
def pretty(secs):return f'{secs//60} 分 {secs%60:02d} 秒'
wait=sum(x['wait_s'] or 0 for x in jobs.values())
hold=sum(x['hold_s'] or 0 for x in jobs.values())
holds=[x['hold_s'] for x in jobs.values() if x['hold_s']]
rows=[]; lines=[];components=[]
def format_value(x,div=1,tag=''):
    return '—' if x is None else f'{x/div:.3f}'+tag
def mid(x):
    if isinstance(x,str) and x.startswith('['):return median(json.loads(x)[1:])
    return float(x) if x else None
for s in e.SUITE:
    a=labels[s];ticket=jobs.get(a,{})
    complete=bool(ticket.get('end'))
    info=manual.get(a)
    b=select.get(s)
    linefile=d/(a+'-trials.csv')
    data=list(csv.DictReader(linefile.open())) if linefile.exists() and complete and a not in errors else []
    ctrl=next((r for r in data if r['tag']=='cycles'),None)
    clean=read('lease-'+a+'.json',{}).get('exclusive') is True
    ok=bool(b and complete and clean and ctrl and physical and ticket.get('status')==0 and not errors.get(a))
    detail=b.get('detail_200pct') if b and s=='perfume_glass' else (False if s=='perfume_glass' else None)
    if s=='perfume_glass' and detail is not True:ok=False
    stage='待排'
    if ticket.get('request'):stage='排队中'
    if ticket.get('take'):stage='执行中'
    if complete:stage='无有效配对'
    trial=[];sample=None; ms=neo=cy_noise=neo_noise=bias=worst=rate=None; evidence=''
    if complete and clean and ctrl and a not in errors and ticket.get('status')==0:
        ms=float(ctrl['ms']);cy_noise=float(ctrl['noise_pct'])
        if ok:
            assert b['head']==l.head and b['owner']==ticket['owner'] and b['cycles_ms']==ms
            trial=[r for r in data if r['tag']==b['tag'] and int(r['cap'])==b['cap']]
            assert sorted(int(r['seed']) for r in trial)==sorted(b['seeds'])
            assert all(r['noise_ok']=='True' and r['energy_ok']=='True' for r in trial)
            assert ctrl['energy_ok']=='True'
            neo=b['neo_ms']; rate=ms/neo; stage='通过'
            assert neo==median([float(t['ms']) for t in trial])
        else:
            # Show only complete pairs, even in the rejected row. Don't turn them into rates.
            available=[r for r in data if r['tag'] not in ('cycles','control') and r['clean']=='True' and not r['tag'].startswith('diag-')]
            if available:
                trial=[min(available,key=lambda r:float(r['noise_pct']))]
                neo=float(trial[0]['ms']);stage='未过，列最低噪声实测单帧'
        if s=='perfume_glass' and not ok:
            rejected=read('perfume/numeric-only.json',{})
            if rejected.get('owner')==ticket['owner'] and rejected.get('head')==l.head:
                trial=[r for r in data if r['tag']==rejected['tag'] and int(r['cap'])==rejected['cap']]
                assert sorted(int(r['seed']) for r in trial)==sorted(rejected['seeds'])
                neo=median(float(r['ms']) for r in trial)
        if trial:
            neo_noise=max(float(r['noise_pct']) for r in trial)
            bias=max(abs(float(r['bias_pct'])) for r in trial)
            worst=max(float(r['worst_pct']) for r in trial)
            sample=trial[0]['cap']
            if trial[0]['tag'].startswith('auto'):sample+=' / '+trial[0]['tag'][4:]
        evidence=linefile.name
    if complete and linefile.is_file():evidence=linefile.name
    if a in errors:stage='复核未过'
    if complete and not clean:stage='无独占或未取得有效回执'
    if info:stage=('通过，' if ok else '')+info
    if ok and trial:
        def value(k):
            z=[mid(t[k]) for t in trial]
            if all(x is not None for x in z):return median(z)
        components.append(dict(scene=s,cycles_ms=ms,neo_ms=neo,target_ms=ms/10,shortfall_ms=neo-ms/10,
             effective_spp=value('avg_spp'),trace_ms=value('trace'),denoise_ms=value('denoise'),speedup=rate))
    row=dict(scene=s,name=names[s],**common,certified=ok,detail_200pct=detail,temporal=False if s=='film' else None,
             ticket=a,owner=ticket.get('owner'),reference_spp=ref[s],neo_setting=sample,
             cycles_ms=ms,neo_ms=neo,cycles_noise_pct=cy_noise,neo_noise_pct=neo_noise,
             neo_abs_bias_pct=bias,neo_worst_rgb_pct=worst,ratio=rate,result=stage,evidence=evidence)
    rows.append(row)
    name=f'[{names[s]}]({evidence})' if evidence else names[s]
    lines.append('| '+' | '.join([name,sample or '—',format_value(ms,1000),format_value(neo,1000),format_value(cy_noise),
                          format_value(neo_noise),format_value(bias),format_value(worst),format_value(rate,1,'×'),stage])+' |')
dump('summary.csv',rows)
dump('components.csv',components)
summary=e.summarize(rows)
counts=dict(certified=sum(int(x['certified']) for x in rows),tickets_completed=len(holds),
            scenes_with_ticket=sum(int(bool(jobs.get(a,{}).get('end'))) for a in labels.values()),
            measured_scenes=sum(1 for r in rows if r['cycles_ms'] and r['neo_ms']),
            wait_s=wait,hold_s=hold,longest_lease_s=max(holds),full_suite=summary)
l.write(dict(**counts,rows=rows),d/'totals.json')
table=['| 场景 | Neo 上限或样本 / 阈值 | Cycles 秒 | Neo 秒 | Cycles 噪声 % | Neo 噪声 % | Neo 整图偏差绝对值 % | 最差通道 % | 倍数 | 判定 |',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|---|',*lines]
(d/'TABLE.md').write_text('\n'.join(table)+'\n')
print(counts)
print('waiting',pretty(wait),'held',pretty(hold))
for z in components:print(z['scene'],*(f'{a:.3f}' if isinstance(a,float) else a for a in list(z.values())[1:]))

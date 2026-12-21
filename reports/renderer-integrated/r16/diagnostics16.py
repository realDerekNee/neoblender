"""Derive a troubleshooting ledger. These values never feed qualification."""
from receipts16 import *
import statistics as st
archive=[]
def extract(file):
    body=file.read_text()
    for s in body.splitlines():
        if any(m in s for m in ['unverified Blender','DISCARD','REJECT encoder','footprint guard','StorageFull','Caused GPU Hang Error','ErrorInnocentVictim','AssertionError']):
            yield s.strip()[:430]
for label,d in q.items():
    if not d.get('rc'):continue
    folder=r/label
    if label.startswith('stage-'):folder=r/'reel'/label.removeprefix('stage-')/'film'
    if label.startswith('reel-base'):folder=r/'reel/base/film'
    if label.startswith(('movieRef','filmCtrl')):folder=r/'reel/base/control'
    log=r/('job-'+label+'.log')
    results=[]
    for f in folder.rglob('run.log'):
        meta=f.with_name('request.json')
        if not meta.is_file() or read(meta)['owner']!=d.get('owner'):continue
        events=list(extract(f))
        if not events:continue
        results.append(dict(label=label,owner=d.get('owner'),rc=d['rc'],path=str(f.relative_to(r)),
                       sha=sha(f),first=events[0],last=events[-1]))
    if not results:
        events=list(extract(log))
        results.append(dict(label=label,owner=d.get('owner'),rc=d['rc'],path=log.name,sha=sha(log),
                      first=events[0] if events else 'see job log',last=events[-1] if events else 'unclassified'))
    archive.extend(results)
table(archive,r/'diagnostics.csv')
probe=[]
for label in ['monster','monsterPanel','springNative','springBuffer','volume','volumeSeries']:
    if label not in q or not q[label].get('rc'):continue
    root=r/label
    if label in ('volume','volumeSeries'):root=root/'volume'
    for name,tree in trees.items():
        f=root/name/'quality.json'
        if not f.exists():continue
        a=read(f)
        item=a.get('pair',a)
        assert item['owner']==q[label]['owner'] and item['head']==tree
        trace=None
        if label.startswith('monster'):
            trace=st.median(read(f.parent/'trace/result.json')['result']['trace_ms'][1:])
        ms=item['ms'] if label in ('volume','volumeSeries') else st.median(item['ms'][1:])
        z=a['neo']
        probe.append(dict(ticket=label,owner=item['owner'],excluded=True,stage=name,noise=z['noise_pct'],bias=z['bias_pct'],
                        channel=z['worst_pct'],raw_neo_ms=ms,raw_trace=trace,sha=sha(f)))
if probe:table(probe,r/'no-score.csv')
rows=[]
folder=r/'perfumeGuide'
assert q['perfumeGuide']['rc']!=0
for tag in ['cycles','base-240-365','transmission-240-365','base-240-2027','transmission-240-2027']:
    checks=read(folder/tag/'check.json')
    z=read(folder/tag/'record.json')
    assert z['owner']==q['perfumeGuide']['owner'] and sha(z['row']['png'])==z['display']
    for area in ('dark','right','reflection'):
        rows.append(dict(tag=tag,excluded=True,area=area,**checks[area],reference=z['reference'],png_sha=z['display'],linear_sha=z['raw']))
table(rows,r/'perfume-diagnostic.csv')
print(len(archive),'failure records',len(probe),'non-scoring traces',len(rows),'visual ROI rows')

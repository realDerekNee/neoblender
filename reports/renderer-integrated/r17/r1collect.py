"""Check the device and raw FIFO evidence before serializing the portable R1 ledger."""
from score17 import *
from common17 import l
from r1verify import group
from scene_profile import require_saved
from seed14 import verify
import re
raw={row[0]:row[2] for row in csv.reader((r/'intermediates.csv').open()) if len(row)==3}
def original(path,digest):
    assert (sha(path) if path.exists() else raw[str(path.relative_to(r))])==digest
def products(folder,owner):
    ctrl=folder/'cycles'
    c=read(ctrl/'record.json')
    j=job(ctrl,owner)
    assert c['owner']==owner and c['clean'] and c['row']['denoise_gpu'] and c['row']['device']=='METAL'
    assert c['row']['version']=='02f0899d78e3'
    original(ctrl/f"{c['scene']}_{c['cap']}spp.f32",c['raw'])
    for p in sorted(folder.glob('*/audit.json'),key=lambda p:read(p.with_name('record.json'))['seed']):
        if p.parent==ctrl:continue
        z=read(p.with_name('record.json'))
        a=read(p)
        name=a['stage']
        b=read(r/'builds'/(name+'.json'))
        m=job(p.parent,owner,b['tree'],b['sha256']['gpu_bench'])
        assert z['owner']==owner and z['head']==b['tree'] and z['clean']
        assert z['scene']==c['scene'] and z['reference']==c['reference']
        original(p.parent/f"{z['scene']}_{z['cap']}spp.f32",z['raw'])
        log=(p.parent/'run.log').read_text()
        h,=[json.loads(t[10:]) for t in log.splitlines() if t.startswith('BENCH_HOT ')]
        row=z['row']
        assert h==row['steps'] and row['denoiser']=='oidn-quality-metal' and row['device']=='metal'
        assert z['flags']==m['flags'] and h['seed']==z['seed'] and h['cap']==z['cap']
        assert z['flags']['NB_SCENE_TRANSPORT'] and 'nb: specialized directional' not in log
        assert a['pass_pair']==matches(z['linear'],c['linear'])
        tiles=re.findall(r'nb: trace tiles=(\d+) path_cap=(\d+) final_cap=\d+ max_paths=(\d+) max_ms=([\d.]+)',log)
        bounded=len(tiles)==4 and all(int(n)>0 and int(cap)==131072 and int(size)<=131072 and 0<float(ms)<=20.0 for n,cap,size,ms in tiles)
        yield dict(label=good[owner],owner=owner,scene=z['scene'],tag=z['tag'],seed=z['seed'],stage=name,
            program=m['program'],tree=b['tree'],metal=True,profile='scene',cap=z['cap'],actual=row['avg_spp'],
            first=row['active'][0][0],score=z['linear'],raw=z['raw'],source=z['input'],ref=z['reference'],
            flags=z['flags'],emit=bool(a['emit']),safe_tiles=bounded,tiles=tiles,guides=log.count('nb: bounded guides')==4,
            times=h['ms'],ms=row['warm_ms'],trace=row['trace_ms'],denoise=row['denoise_ms'],
            cy=c['linear'],cy_times=c['row']['measured_ms'],cy_ms=c['row']['warm_ms'],cy_spp=c['cap'],cy_raw=c['raw'],cel=j['flags'])
def projects(f,owner):
    c=read(f/'cycles/result.json')['result']
    ref=read(f/'reference.json')
    j=job(f/'cycles',owner,trees['aux'])
    job(f/'capture',owner,trees['aux'])
    data=read(Path(ref['path'])/'result.json')['result']
    assert all(c[k]==data[k] for k in ('transport','version','configured','project_device'))
    assert c['version']=='02f0899d78e3' and c['transport']['backend']=='GPU' and c['persistent']
    verify([json.loads(x.split(' ',1)[1]) for x in (f/'cycles/run.log').read_text().splitlines() if x.startswith('INTEGRATED_SEED_END ')],json.loads(j['command'][-1]),c['transport'])
    cr,=c['rows']
    original(f/'cycles/32-17431.rgb',cr['rgb_sha256'])
    for p in sorted(f.glob('*/quality.json')):
        d=p.parent
        z=read(p)
        req=job(d/'trace',owner,z['tree'],build(z['stage'],'production'))
        trace=read(d/'trace/result.json')['result']
        require_saved(c['transport'],dict(json.loads(req['command'][-1]),**trace))
        proof=read(d/'post/proof.json')
        original(d/'post/2.rgb',proof['sha'])
        assert trace['ms']==z['ms'] and trace['seeds']==[17431]*3
        assert trace['device']=='metal' and trace['denoiser']=='oidn-quality-metal'
        assert cr['ms']==z['cy_ms'] and z['reference']==ref['target'] and z['owner']==owner
        assert req['flags']['NB_ADAPTIVE']==0 and z['quality']==matches(z['neo'],z['cycles'])
        yield dict(label=good[owner],owner=owner,scene=z['scene'],tag=d.name[:-1],seed=z['seed'],stage=z['stage'],
            program=req['program'],tree=z['tree'],metal=True,profile='scene',cap=z['cap'],actual=z['cap'],
            score=z['neo'],raw=proof['sha'],source=z['source']['sha256'],ref=z['reference'],
            flags=req['flags'],emit='tracking camera-visible emitters' in (d/'trace/run.log').read_text(),
            times=z['ms'],ms=z['warm'],trace=med(trace['trace_ms'][1:]),denoise=med(trace['denoise_ms'][1:]),
            cy=z['cycles'],cy_times=cr['ms'],cy_ms=z['cy_warm'],cy_spp=cr['spp'],cy_raw=cr['rgb_sha256'],cel=j['flags'])
rows=[]
for owner,label in good.items():
    if (r/label/'batch/cycles/record.json').is_file():rows.extend(products(r/label/'batch',owner))
    if (r/label/'switch/controls.json').is_file():rows.extend(projects(r/label/'switch',owner))
out=group(rows)
write(rows,r/'r1pairs.json');write(out,r/'r1totals.json');table(out,r/'r1totals.csv')
for x in out:print(x['scene'],x['arm'],*[round(x[k],2) for k in ('ms','trace','denoise','hot_span','order_span')],x['passes'])

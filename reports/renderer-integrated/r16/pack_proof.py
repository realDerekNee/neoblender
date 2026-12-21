"""Build a small manifest of jobs with a clean return. Do not archive images or reseat old timing results."""
from receipts16 import *
trials=[]
for m in sorted(r.rglob('request.json')):
    if not m.with_name('run.log').exists():continue
    rec=read(m)
    owner=rec.get('owner')
    if owner not in good:continue
    if 'exclusive_preflight' not in rec:continue
    folder=m.parent
    command=rec['command']
    app=Path(command[0]).name
    if app not in ('gpu_bench','production','instanced','Blender','neoblender','physics_probe'):continue
    job(folder,owner)
    trials.append(dict(ticket=good[owner],owner=owner,relative=str(folder.relative_to(r)),tree=rec['head'],app=app,exe_sha=rec['program'],
                       cmd_sha=sha(m),log_sha=sha(folder/'run.log')))
table(trials,r/'jobs.csv')
data={}
for label in ['phone','speaker','water','classroom','junk','monsterPanel','volumeSeries','volumeLater']:
    if label not in good.values():continue
    root=r/label
    if label in ('phone','speaker'):
        c=read(root/'cycles/record.json')
        v={k:c['row'][k] for k in ['transport','gpus','blender','w','h','spp','measured_ms','warm_ms','adaptive','denoiser']}
        v.update(source=c['input'],ref=c['reference'],sha=c['raw'],caps=c['cap'],linear=c['linear'])
    elif label in ('classroom','monsterPanel','junk'):
        c=read(root/'cycles/result.json')['result']
        v=dict(control=c['transport'],job=c['rows'],version=c['version'],source=read(root/'input.json')['source']['sha256'],
               backend=read(root/'route.json')['backend'],reference=read(root/'reference.json'))
        if (root/'shared-reference.json').exists():
            v['inputs']=read(root/'shared-reference.json')['streams']
        else:
            v['inputs']=[{k:a[k] for k in ('seed','spp','rgb_sha256')} for a in read(root/'ref/result.json')['result']['rows']]
        peak=max(max(read(f)['peak']) for f in root.rglob('result.json'))
        v.update(peak_bytes=peak)
        if (root/'display-cross.json').exists():v.update(display=read(root/'display-cross.json'))
    elif label=='water':
        c=read(root/'water/cycles/raw.json')
        v={k:c[k] for k in ('w','h','gpus','transport','spp','ms','warm_ms','seed','blender','adaptive','denoiser')}
        v.update(reference=read(root/'water/reference.json'))
    else:
        v=dict(control=read(root/'volume/cycles/rows.json'),reference=read(root/'volume/ref-proof.json'))
    data[label]=v
write(data,r/'controls.json')
print(len(trials),'jobs and',len(data),'sets of control data')

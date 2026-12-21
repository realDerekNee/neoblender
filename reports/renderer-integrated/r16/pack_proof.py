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

# Carry the identity and effective controls of previously built high-sample reference
# images. Deliberately omit all timings from their source rounds.
refs={}
for scene,key,source in [('phone','phone_dark','r12'),('speaker','speaker_light','r15')]:
    file=r.parent/source/'references'/key/'receipt.json'
    s=read(file)
    c=data[scene]
    assert s['linear']==c['ref']==sha(file.parent/'common.npy')
    assert s['row']['transport']==c['transport'] and s['source']==c['source']
    assert s['row']['blender']==c['blender'] and s['row']['device']=='METAL'
    assert not s['row']['adaptive'] and s['row']['denoiser']=='NONE'
    assert s['args']['spp']==8192 and s['args']['chunk']==512
    assert len(set(s['offsets']))==len(s['offsets'])==len(s['chunks'])==16
    assert all(i>=0 and i%512==0 for i in s['offsets'])
    assert set(s['chunks'])=={'chunk_%06d_512.exr'%i for i in s['offsets']}
    assert all(sha(file.parent/'chunks'/k)==h for k,h in s['chunks'].items())
    refs[scene]=dict(round=source,source_sha=s['source'],linear_sha=s['linear'],chunks=s['chunks'],offsets=s['offsets'],
      spp=8192,chunk=512,blender=s['row']['blender'],transport=s['row']['transport'],receipt_sha=sha(file))
d=r/'water/water/raw'
v=read(d/'combine.json')
t=data['water']
assert v['transport']==dict(t['transport'],seed=117) and t['seed']==42
assert v['spp']==8192 and v['denoise']==v['adaptive']==False
chunks={}
for offset in range(0,8192,2048):
    z=read(d/f'chunk{offset}.json')
    assert z['transport']==v['transport'] and z['spp']==2048 and z['offset']==offset and z['seed']==117
    file=d/('chunk_%06d_2048.exr'%offset)
    chunks[file.name]=sha(file)
refs['water']=dict(round='r16',linear_sha=sha(d/'linear.npy'),chunks=chunks,offsets=list(range(0,8192,2048)),spp=8192,
       chunk=2048,blender=v['blender'],transport=v['transport'],receipt_sha=sha(d/'combine.json'))
assert refs['water']['linear_sha']==t['reference']['reference']
write(refs,r/'references.json')

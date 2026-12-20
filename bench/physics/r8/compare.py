"""Paired d110 variants, sharing only immutable geometry and maps with the capture."""
import json, os, subprocess as sp, sys
from pathlib import Path
import numpy as np

src,dest,binary = map(lambda s: Path(s).resolve(),sys.argv[1:4])
tag, samples, *cases = sys.argv[4:]
for case in cases:
    d = dest / case
    d.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        link = d / f.name
        if f.suffix in ('.bin','.png','.rgba','.tga','.hdr','.dat') and not link.exists():
            link.symlink_to(f)
    spec = json.loads((src/'scene.json').read_text())
    if 'actual-rr' in case:
        actual = json.loads((src.parent/'d110-rr.json').read_text())['cycles']
        assert all(actual[k] == v for k,v in spec['cycles'].items())
        spec['cycles'] = actual
    if 'dry' in case or case=='direct':spec['environment'].pop('volume_scatter',None)
    if 'direct' in case:spec['cycles']['max_bounces']=spec['bounces']=0
    if 'single' in case:spec['cycles']['volume_bounces']=0
    if 'nolamps' in case:spec['lights']=[];spec['profiles']=[]
    if 'noshadow' in case:
        for p in spec['profiles']:p['cast_shadow']=False
    if 'noworld' in case:
        spec['environment'].pop('hdri_path',None)
        spec['environment']['strength']=0.
    if 'lamp-' in case:
        i,=[i for i,l in enumerate(spec['lights']) if l['id']==str(i)+case.split('lamp-')[1]]
        spec['lights']=[spec['lights'][i]]
        spec['profiles']=[spec['profiles'][i]]
    if 'noclamp' in case:
        spec['cycles']['sample_clamp_indirect']=spec['limits']['clamp'][1]=0.
    if 'points' in case or 'spots' in case:
        spec['lights'],spec['profiles']=map(list,zip(*[(l,p) for l,p in zip(spec['lights'],spec['profiles']) if (l['kind']['type']=='point')==('points' in case)]))
    if 'matte' in case:
        for m in spec['materials'].values():
            keep={k:v for k,v in m.items() if k=='node_instance'}
            m.clear()
            m.update(base_color=[.5]*3, roughness=0.,metallic=0.,ior=1.,alpha=1.,**keep)
    if 'black' in case:
        audit=json.loads((src/'audit.json').read_text())
        for k,m in spec['materials'].items():
            if audit[k].get('reason')=='unsupported EEVEE_SPECULAR':
                m.clear()
                m.update(base_color=[0.]*3,roughness=0.,metallic=0.,ior=1.,alpha=1.)
    runs=int(os.environ.get('R8_RUNS','1'))
    assert not (d/(tag+'-0.aov')).exists()
    (d/'scene.json').write_text(json.dumps(spec))
    job=dict(out=str(d),spp=int(samples),seed=int(os.environ.get('R8_SEED','117')),ref=True,probe=True,tag=tag,height=spec['height'],runs=runs)
    print('start',case,flush=True)
    env=dict(os.environ, NB_ADAPTIVE="0",NB_RENDER_CORE="1",NB_DUMP_AOV=str(d/'probe'))
    with (d/(tag+'.log')).open('w') as log:
        lease=[sys.executable,'bench/physics/gpu_fifo.py']
        if os.environ.get('R8_LEASE'):
            if int(Path(os.environ['NB_BENCH_LOCK']).read_text())!=os.getppid():
                raise RuntimeError("Missing parent FIFO lease")
            lease=[]
        sp.run([*lease,'nice','-n','12',str(binary),json.dumps(job)],env=env,stdout=log,stderr=sp.STDOUT,check=True)
    txt=(d/(tag+'.log')).read_text()
    result,=[json.loads(s[7:]) for s in txt.splitlines() if s.startswith('RESULT ')]
    assert result['device']=='metal' and result['denoiser']=='none' and 'Metal retry' not in txt
    for i in range(runs):
        a=np.fromfile(d/f'{tag}-{i}.aov','<f4',offset=8).reshape(3,spec['height'],spec['width'],3)[0]
        assert np.isfinite(a).all()
        print(case,i,float(a.mean()),a.mean((0,1)),result['trace_ms'][i],flush=True)

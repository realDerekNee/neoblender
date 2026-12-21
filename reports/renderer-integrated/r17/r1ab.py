"""Validate independent ABBA diagnostics. No score migration to the original matrix."""
from score17 import *
from common17 import w,l
import sys
sys.path.insert(0,str(w/'src/bench/integrated'))
sys.modules.pop('release_policy',None)
from paired_instance import warm,check_trace,layer_samples
from seed14 import verify
order=['aux','auxR1','auxR1','aux']
version={t:read(r/'builds'/(t+'.json'))['tree'] for t in set(order)}
raw={z[0]:z[2] for z in csv.reader((r/'intermediates.csv').open()) if len(z)==3}
def hashed(path,s):
    assert (sha(path) if path.exists() else raw[str(path.relative_to(r))])==s
def scene(f,owner):
    c=read(f/'cycles/result.json')['result']
    ctrl=c['rows'][0]
    ref=read(f/'reference.json')
    refdata=read(Path(ref['path'])/'result.json')['result']
    assert all(c[k]==refdata[k] for k in ['transport','configured','project_device','version'])
    assert c['version']==ref['version']=='02f0899d78e3' and ref['seed']==[233,9941]
    st=c['transport']
    assert st['rt']=='ON' and st['backend']=='GPU' and c['persistent']
    assert (ctrl['spp'],ctrl['seed'])==(32,17431)
    hashed(f/'cycles/32-17431.rgb',ctrl['rgb_sha256'])
    req=job(f/'cycles',owner,version['aux'])
    verify([json.loads(x.split(' ',1)[1]) for x in (f/'cycles/run.log').read_text().splitlines() if x.startswith('INTEGRATED_SEED_END ')],json.loads(req['command'][-1]),st)
    for z in f.glob('capture*'):job(z,owner,version['aux'])
    for i,t in enumerate(order):
        p=f/('post'+str(i))
        x=read(p/'quality.json')
        u=job(p,owner,version[t])
        assert x['stage']==t and x['tree']==version[t] and x['owner']==owner
        assert x['binary']==build(t,'instanced') and x['reference']==ref['target']
        assert x['source']['sha256']==ref['source'] and x['control']==ctrl['rgb_sha256']
        assert x['cy_ms']==ctrl['ms'] and x['cap']==12 and x['seed']==17431
        assert Path(u['flags']['R17_OWN_INSTANCED']).name=='instanced'
        d=read(p/'result.json')
        assert d['peak'][1]<27*2**30
        post=d['result']
        assert all(post[k]==c[k] for k in ('version','configured','project_device'))
        assert all(post[k]==st[k] for k in ('camera','frame','view','look','exposure','gamma'))
        assert x['ms']==[a['ms'] for a in post['rows']] and x['output']==post['rows'][-1]['sha']
        for j,y in enumerate(post['rows']):hashed(p/(str(j)+'.rgb'),y['sha'])
        for name,enabled,override in st['layers']:
            if not enabled:continue
            trace=post.get('layer_traces',{}).get(name,post.get('trace'))
            spp=layer_samples(post.get('layer_mode','USE'),12,override)
            assert spp==x['budgets'][name] and 'Apple M4 Pro' in trace['device']
            check_trace(trace,st,spp,x['seed'])
        assert x['quality']==matches(x['neo'],x['cycles'])
        assert warm(x['ms'])==x['warm'] and warm(x['cy_ms'])==x['cy_warm']
        yield row(x['scene'],owner,i,t,x['ms'][1:],x['cy_warm'],x['output'],x['neo'],x['cycles'],x['reference'])
def volume(f,owner):
    c=read(f/'reference.json')
    ctrl=read(f/'cycles/rows.json')
    assert len(ctrl)==len(set(z['linear'] for z in ctrl))==4
    for j,z in enumerate(ctrl):
        job(f/'cycles'/f'part{j}',owner,version['aux'])
        assert z['seed']==17431+j*7919 and z['ms']>0 and z['version']=='02f0899d78e3'
        assert len(z['device'])==1 and 'Apple M4 Pro' in z['device'][0]
    assert c['ms']==sum(z['ms'] for z in ctrl)
    assert read(f/'ref-proof.json')['ref']==c['reference']
    for i,t in enumerate(order):
        p=f/(str(i)+'-'+t)
        x=read(p/'quality.json')
        assert x['cycles']==c['cycles'] and x['stage']==t and x['head']==version[t] and x['owner']==owner and x['clean']
        assert x['reference']==c['reference'] and x['seed']==42
        p=p/'neo-42'
        u=job(p,owner,version[t],build(t,'gpu_bench'))
        f1=u['flags']
        assert f1['NB_DEBUG']==1 and f1['NB_RENDER_CORE']==0 and f1['NB_WAVEFRONT']==1
        assert not any(k in f1 for k in ('NB_CLAMP_INDIRECT','NB_PHYSICS_UNCLAMPED'))
        log=(p/'run.log').read_text()
        assert 'metal wf ' in log and 'vol true' in log
        d=read(p/'result.json')
        assert d['row']['spp']==640 and d['row']['device']=='metal' and d['hot']['seed']==42
        hashed(p/'035_640spp.f32',d['raw'])
        yield row('volume',owner,i,t,d['hot']['ms'],c['ms'],d['raw'],x['neo'],x['cycles'],x['reference'])
def row(scene,owner,i,t,hot,c_ms,digest,neo,c,ref):
    assert len(hot)==2 and min(hot)>0 and c_ms>0
    return dict(scene=scene,owner=owner,position=i,stage=t,tree=version[t],hot1=hot[0],hot2=hot[1],
       ms=med(hot),cycles_ms=c_ms,noise=neo['noise_pct'],c_noise=c['noise_pct'],bias=neo['bias_pct'],
       worst=neo['worst_pct'],c_bias=c['bias_pct'],c_worst=c['worst_pct'],passed=matches(neo,c),output=digest,ref=ref)
data=[]
for owner,label in good.items():
    f=r/label/'repeat'
    if not f.exists():continue
    z=list(volume(f/'volume',owner) if (f/'volume').exists() else scene(f,owner))
    assert len(z)==4 and len({x['ref'] for x in z})==len({x['cycles_ms'] for x in z})==1
    data+=z
    print(z[0]['scene'],[round(x['ms'],2) for x in z],sum(x['passed'] for x in z),'of 4',len({x['output'] for x in z}),'distinct images')
if data:table(data,r/'r1ab.csv')

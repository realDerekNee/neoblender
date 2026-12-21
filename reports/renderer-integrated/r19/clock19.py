"""The sole timed Cycles control for each product is started before comparing the four Neo builds."""
from pathlib import Path
import csv,json,hashlib,subprocess as sp,statistics
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def digest(data):return hashlib.sha256(data).hexdigest()
meta={}
for name in ('aux','emitter','compiler','candidate'):
    src=read(r/f'builds/{name}.json')['tree']
    key='bench/cycles_gpu_bench.py'
    blob=sp.check_output(['git','rev-parse',src+':'+key],text=True).strip()
    body=sp.check_output(['git','show',src+':'+key])
    assert digest(body)==digest((Path('.integrate/rr19/src')/key).read_bytes())
    meta[name]=dict(tree=src,bridge=key,sha256=digest(body),blob=blob)
assert len({x['blob'] for x in meta.values()})==1
for tag,cap in [('phonePair',144),('speakerPair',80)]:
    folder=r/'evidence'/tag
    req=read(folder/'cycles/request.json')
    path=Path(req['command'][0])
    assert path.name=='Blender' and req['command'][-3].endswith('/'+key)
    assert req['program']==digest(path.read_bytes())==meta.setdefault('blender',req['program'])
    ctrl=read(folder/'cycles/record.json')
    assert ctrl['owner']==req['owner'] and ctrl['head']==req['head']==meta['aux']['tree']
    assert ctrl['clean'] and ctrl['row']['warm_ms']==statistics.median(ctrl['row']['measured_ms'])
    for name in ('aux','emitter','compiler','candidate'):
        for seed in (365,2027,7919):
            d=folder/f'{name}-{cap}-{seed}'
            x=read(d/'record.json')
            q=read(d/'request.json')
            assert x['owner']==q['owner']==ctrl['owner'] and x['head']==q['head']==meta[name]['tree']
            assert x['reference']==ctrl['reference'] and x['seed']==seed and x['clean']
            assert q['program']==read(r/f'builds/{name}.json')['sha256']['gpu_bench']
    print(tag,ctrl['owner'],req['program'][:12],meta['candidate']['blob'][:12])
(r/'clock-source.json').write_text(json.dumps(meta,indent=2)+'\n')

"""Revalidate paired project receipts. No exposure rescaling and no unpaired times."""
from score17 import *
from common17 import l,w
import sys,numpy as np
sys.path.insert(0,str(w/'src/bench/integrated'))
sys.modules.pop('release_policy',None)
from paired_instance import check_trace,warm,layer_samples
from seed14 import verify
def projects():
    rows=[]
    for owner,label in good.items():
        f=r/label
        if not (f/'quality.json').exists():continue
        x=read(f/'quality.json')
        if 'budgets' not in x:continue
        tag=x['stage']
        assert good[x['owner']]==label and x['tree']==trees[tag] and x['binary']==build(tag,'instanced')
        ref=read(f/'reference.json')
        assert ref['target']==x['reference'] and ref['source']==x['source']['sha256']
        assert ref['seed']==[233,9941] and ref['hashes'][0]!=ref['hashes'][1]
        peaks=[]
        for path in sorted(f.glob('*/request.json')):
            folder=path.parent
            req=job(folder,owner,x['tree'])
            z=read(folder/'result.json')
            peaks.append(z['peak'][1])
            p=z['result']
            if folder.name in ('cycles','ref'):
                verify([json.loads(line.split(' ',1)[1]) for line in (folder/'run.log').read_text().splitlines()
                   if line.startswith('INTEGRATED_SEED_END ')],json.loads(req['command'][-1]),p['transport'])
        c=read(f/'cycles/result.json')['result']
        post=read(f/'post/result.json')['result']
        refdata=read((Path(ref['path']) if ref['cached'] else f/'ref')/'result.json')['result']
        assert all(c[k]==refdata[k] for k in ['transport','configured','project_device','version'])
        assert c['version']==ref['version']=='02f0899d78e3'
        st=c['transport']
        assert st['rt']=='ON' and st['backend']=='GPU' and c['persistent']
        assert c['rows'][0]['ms']==x['cy_ms'] and [a['ms'] for a in post['rows']]==x['ms']
        assert all(post[k]==c[k] for k in ('version','configured','project_device'))
        assert all(post[k]==st[k] for k in ('camera','frame','view','look','exposure','gamma'))
        assert max(peaks)<=27*2**30
        trace=[0.,0.,0.]
        for name,active,override in st['layers']:
            if not active:continue
            data=post.get('layer_traces',{}).get(name,post.get('trace'))
            spp=layer_samples(post.get('layer_mode','USE'),x['cap'],override)
            assert spp==x['budgets'][name]
            check_trace(data,st,spp,x['seed'])
            assert 'Apple M4 Pro' in data['device']
            assert len(data['trace_ms'])==3
            trace=[a+b for a,b in zip(trace,data['trace_ms'])]
        assert x['cy_warm']==warm(x['cy_ms']) and x['warm']==warm(x['ms'])
        n,y=x['neo'],x['cycles']
        assert x['quality']==matches(n,y)
        rows.append(dict(scene=x['scene'],stage=tag,owner=owner,neo_ms=x['warm'],c_ms=x['cy_warm'],difference=x['warm']-x['cy_warm'],
             trace_ms=warm(trace),noise=n['noise_pct'],c_noise=y['noise_pct'],bias=n['bias_pct'],worst=n['worst_pct'],
             c_bias=y['bias_pct'],c_worst=y['worst_pct'],quality=x['quality'],ratio=x['cy_warm']/x['warm'] if x['quality'] else None,
             peak_GiB=max(peaks)/2**30,source=ref['source'],ref=ref['target'],tree=x['tree'],layers=json.dumps(x['budgets'],ensure_ascii=False)))
    return rows
if __name__=='__main__':
    items=projects()
    table(items,r/'projects.csv')
    for item in items:print(item['scene'],item['quality'],round(item['trace_ms']),round(item['peak_GiB'],2))

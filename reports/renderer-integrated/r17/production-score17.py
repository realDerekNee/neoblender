"""Reproduce proof for a diagnostic 12 spp production fallback. Keep separate from instances."""
from score17 import *
from common17 import l
from scene_profile import require_saved
from seed14 import verify
def run():
    rows=[]
    for own,label in good.items():
        f=r/label
        if not (f/'controls.json').exists():continue
        inp=read(f/'input.json')
        c=read(f/'cycles/result.json')['result']
        j=job(f/'cycles',own,trees['aux'])
        verify([json.loads(a.split(' ',1)[1]) for a in (f/'cycles/run.log').read_text().splitlines()
            if a.startswith('INTEGRATED_SEED_END ')],json.loads(j['command'][-1]),c['transport'])
        job(f/'capture',own,trees['aux'])
        ref=read(f/'reference.json')
        base=read(Path(ref['path'])/'result.json')['result']
        assert all(c[k]==base[k] for k in ('transport','version','configured','project_device'))
        assert c['version']==ref['version']=='02f0899d78e3' and c['persistent']
        assert c['transport']['backend']=='GPU' and c['transport']['rt']=='ON' and not c['transport']['compositor']
        for tag in trees:
            d=f/tag
            if not (d/'quality.json').exists():continue
            z=read(d/'quality.json')
            assert z['stage']==tag and z['tree']==trees[tag] and z['owner']==own
            assert z['source']==inp['source'] and ref['source']==z['source']['sha256'] and z['reference']==ref['target']
            assert z['seed']==17431 and z['cap']==12 and z['backend']=='production'
            m=job(d/'trace',own,trees[tag],build(tag,'production'))
            q=read(d/'trace/result.json')
            cfg=json.loads(m['command'][-1])
            require_saved(c['transport'],dict(cfg,**q['result']))
            data=q['result']
            assert data['ms']==z['ms'] and data['denoiser']=='oidn-quality-metal' and data['device']=='metal'
            assert data['seeds']==[17431]*3 and c['rows'][0]['ms']==z['cy_ms']
            assert z['warm']==med(z['ms'][1:]) and z['cy_warm']==med(z['cy_ms'][1:])
            assert matches(z['neo'],z['cycles'])==z['quality']
            n,y=z['neo'],z['cycles']
            rows.append(dict(scene=z['scene'],stage=tag,owner=own,neo_ms=z['warm'],c_ms=z['cy_warm'],span=abs(z['ms'][2]-z['ms'][1]),
                trace=med(data['trace_ms'][1:]),denoise=med(data['denoise_ms'][1:]),noise=n['noise_pct'],c_noise=y['noise_pct'],
                bias=n['bias_pct'],worst=n['worst_pct'],c_bias=y['bias_pct'],c_worst=y['worst_pct'],
                quality=z['quality'],ratio=z['cy_warm']/z['warm'] if z['quality'] else None,tree=z['tree'],ref=z['reference']))
    if rows:table(rows,r/'fallback.csv')
    for z in rows:
        if z['stage'] in ('base','aux'):print(z['scene'],z['stage'],z['quality'],*[round(z[k],3) for k in ('neo_ms','c_ms','trace','denoise','noise','c_noise','bias','worst')])
if __name__=='__main__':run()

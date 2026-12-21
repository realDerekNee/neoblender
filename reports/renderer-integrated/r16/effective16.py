"""Normalize controls emitted by each GPU implementation. Capture raw backend values too."""
import csv
import math

CTRL=('sample_clamp_direct','sample_clamp_indirect','blur_glossy')
DEPTH=('max_bounces','glossy_bounces','diffuse_bounces','transmission_bounces','volume_bounces','transparent_max_bounces')
NATIVE=(
    ('max_bounces','diffuse_bounces','glossy_bounces','transmission_bounces'),
    ('transparent_max_bounces','volume_bounces','blur_glossy','filter_width'),
    ('sample_clamp_direct','sample_clamp_indirect','caustics_reflective','caustics_refractive'))
def check(src,entry):
    profile=entry['profile']
    values=entry['actual']
    if profile=='instance':
        assert len(values)==3 and all(len(a)==4 for a in values)
        actual={k:b for keys,a in zip(NATIVE,values) for k,b in zip(keys,a)}
        for k,v in actual.items():assert math.isclose(v,src[k],abs_tol=1e-7,rel_tol=1e-7)
        return [actual[k] for k in CTRL+DEPTH]
    assert profile in ('scene','NB_SCENE_EFFECTIVE')
    assert values==[src[k] for k in CTRL+DEPTH]
    return values

def collect():
    from receipts16 import r, read, write, job, sha
    controls=read(r/'controls.json')
    rows=[]
    for a in csv.DictReader((r/'still-seeds.csv').open()):
        scene,name,engine=a['scene'],a['stage'],a['engine']
        c=controls[scene]
        f=r/scene
        if engine=='gpu_bench':
            d=(f/'water'/name/('neo-'+a['seed']) if scene=='water' else f/('-'.join([name,a['cap'],a['seed']])))
            req=job(d,a['owner'],a['tree'])
            expected=req['flags']['NB_SCENE_TRANSPORT']
            effective=[k.split('NB_SCENE_EFFECTIVE ',1)[1].strip()
                       for k in (d/'run.log').read_text().splitlines() if 'NB_SCENE_EFFECTIVE ' in k]
            assert effective and set(effective)=={expected}
            profile='NB_SCENE_EFFECTIVE'
            values=[float(k) for k in expected.split(',')]
            adaptive=req['flags']['NB_ADAPTIVE']
            assert adaptive==dict(phone=.017,speaker=.03,water=.005)[scene]
            src=c['transport']['source']
        else:
            d=f/name/'trace'
            req=job(d,a['owner'],a['tree'])
            result=read(d/'result.json')['result']
            export=read(f/name/'export.json')
            assert export['controls']==sha(f/export['from_stage']/'controls.json')
            src=c['control']
            assert [result['width'],result['height']]==src['res']
            adaptive=None
            if engine=='production':
                assert result['applied_profile']=='scene' and result['controls']==result['source_controls']
                assert result['transport_depth']==result['path_limits'][:2] and result['seeds']==[int(a['seed'])]*3
                profile='scene'
                values=result['controls']+result['path_limits']
            else:
                assert engine=='instanced' and result['spp']==int(a['cap']) and not result['archive']['fallback']
                profile='instance'
                values=result['effective_controls']
        entry=dict(scene=scene,stage=name,seed=int(a['seed']),owner=a['owner'],profile=profile,actual=values,
                   adaptive_threshold=adaptive,cmd_sha=sha(d/'request.json'),log_sha=sha(d/'run.log'))
        check(src,entry)
        rows.append(entry)
    write(rows,r/'effective.json')
    print(len(rows),'GPU transport checks passed against Cycles controls and all six depth limits')

if __name__=='__main__':collect()

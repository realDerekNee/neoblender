"""Recompute qualifications from the portable R16 evidence, without a GPU or raw frames.

This validates ledger consistency. Re-rendering or hashing the source pixels requires
the local assets and is a separate operation. Run with Python 3.11+.
"""
import csv
import json
import math
import re
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median
from effective16 import check

R = Path(__file__).resolve().parent
EXPECTED = {
    'phone': (144, {365, 2027, 7919}, 'gpu_bench'),
    'speaker': (80, {365, 2027, 7919}, 'gpu_bench'),
    'water': (256, {171, 353, 7919}, 'gpu_bench'),
    'classroom': (12, {17431}, 'production'),
    'junk': (12, {17431}, 'instanced'),
}
DEVICE = ['Apple M4 Pro (GPU - 20 cores)']
PROJECTS = {'classroom','junk'}

def csvrows(file):
    with (R / (file + '.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def digest(x):
    assert re.fullmatch('[a-f0-9]{64}',x)

def eq(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-10), (a,b)

def spread(values):
    return max(values)-min(values)

def timing(t,scene):
    assert all(math.isfinite(x) and x>0 for x in t)
    # The existing caustics harness selects the upper middle hot observation on both sides.
    return sorted(t)[len(t)//2] if scene=='water' else median(t)

def check_linear(x):
    a,n,b,c,y,z = (float(x[k]) for k in ('noise','cy_noise','bias','cy_bias','channel','cy_channel'))
    assert all(math.isfinite(i) for i in (a,n,b,c,y,z))
    return 0<=a<=n and abs(b)<=2 and abs(c)<=2 and 0<=y<=3 and 0<=z<=3

def controls(key,source):
    def depths(m):
        return [m[k] for k in ('max_bounces','glossy_bounces','diffuse_bounces',
                      'transmission_bounces','volume_bounces','transparent_max_bounces')]
    if key in PROJECTS:
        c = source['control']
        assert source['version']=='02f0899d78e3'
        assert c['devices']==DEVICE and c['backend']=='GPU' and c['res']==[1920 if key=='classroom' else 2160,1080]
        assert len(depths(c))==6 and min(depths(c))>=0
        assert 0<source['peak_bytes']<=32*1024**3
        assert source['backend']==EXPECTED[key][2]
        j, = source['job']
        assert j['spp']==32 and j['seed']==17431 and len(j['ms'])==3
        assert sorted((s['seed'],s['spp']) for s in source['inputs'])==[(233,256),(9941,256)]
        if key=='classroom':
            cross=source['display']
            assert cross['input']==source['source'] and cross['cross_db']>=40 and cross['reference_check_only']
        return source['reference']['ref'],timing(j['ms'][1:],key),source['reference']['cycles']
    t=source['transport']
    assert (t['device'],t['metal'])==('GPU',DEVICE)
    assert t['depth']==depths(t['source'])
    assert t['controls']==[t['source'][k] for k in ('sample_clamp_direct','sample_clamp_indirect','blur_glossy')]
    assert source['spp']==dict(phone=256,speaker=32,water=8192)[key]
    if key=='water':
        eq(source['warm_ms'],timing(source['ms'][1:],key))
        return source['reference']['reference'],source['warm_ms'],source['reference']['cycles']
    eq(source['warm_ms'],timing(source['measured_ms'],key))
    return source['ref'],source['warm_ms'],source['linear']

def verify():
    if not __debug__: raise SystemExit('Assertions are required')
    trees={x['name']:x['tree'] for x in csvrows('stages')}
    assert len(trees)==16
    programs={}
    for stage,h in trees.items():
        b=json.loads((R/'builds'/(stage+'.json')).read_text())
        assert b['tree']==h and b['stage']==stage
        programs[stage]=b['sha256']
    leases=csvrows('leases')
    clean={}
    previous=0
    for ticket in leases:
        a,b,e=map(int,[ticket['request'],ticket['start'],ticket['end']])
        assert previous<=a<=b<=e and b-a==int(ticket['wait_s'])
        assert 0<e-b==int(ticket['lease_s'])<=570
        previous=e
        if ticket['exit']=='0':
            owner=ticket['owner']
            assert owner and owner not in clean
            clean[owner]=ticket['label']
    jobs=set()
    for v in csvrows('jobs'):
        for k in ('exe_sha','cmd_sha','log_sha'):digest(v[k])
        assert clean[v['owner']]==v['ticket']
        jobs.add((v['owner'],v['tree'],v['app'],v['exe_sha']))
    for z in csvrows('diagnostics')+csvrows('no-score')+csvrows('reel-rejected-refs'):
        assert z['owner'] not in clean
    data=json.loads((R/'controls.json').read_text())
    refs={key:controls(key,src) for key,src in data.items()}
    assert set(refs)==set(EXPECTED)
    high=json.loads((R/'references.json').read_text())
    assert set(high)==set(EXPECTED)-PROJECTS
    for scene,v in high.items():
        assert v['linear_sha']==refs[scene][0]
        assert v['spp']==8192 and v['blender']==data[scene]['blender']=='5.3.0'
        assert len(set(v['offsets']))==len(v['offsets'])==len(v['chunks'])==8192//v['chunk']
        assert set(v['chunks'])=={'chunk_%06d_%d.exr'%(i,v['chunk']) for i in v['offsets']}
        assert all(i>=0 and i%v['chunk']==0 for i in v['offsets'])
        for h in v['chunks'].values():digest(h)
        if scene=='water':
            assert v['transport']==dict(data[scene]['transport'],seed=117) and data[scene]['seed']==42
        else:
            assert v['source_sha']==data[scene]['source'] and v['transport']==data[scene]['transport']
    emitted=json.loads((R/'effective.json').read_text())
    actual={(x['scene'], x['stage'], str(x['seed'])):x for x in emitted}
    proofs={(x['owner'], x['cmd_sha'], x['log_sha']) for x in csvrows('jobs')}
    assert len(actual)==len(emitted)==len(csvrows('still-seeds'))
    results=defaultdict(list)
    for x in csvrows('still-seeds'):
        scene,stage=x['scene'],x['stage']
        assert clean[x['owner']]==scene and x['tree']==trees[stage]
        cap,_,app=EXPECTED[scene]
        assert x['engine']==app and int(x['cap'])==cap
        assert (x['owner'],x['tree'],app,programs[stage][app]) in jobs
        if scene!='water': assert 0<float(x['spp'])<=cap
        digest(x['frame_sha'])
        digest(x['ref_sha'])
        raw=actual.pop((scene,stage,x['seed']))
        assert raw['owner']==x['owner'] and (x['owner'],raw['cmd_sha'],raw['log_sha']) in proofs
        assert raw['profile']=={'gpu_bench':'NB_SCENE_EFFECTIVE','production':'scene','instanced':'instance'}[app]
        assert raw['adaptive_threshold']=={'phone':.017,'speaker':.03,'water':.005}.get(scene)
        check(data[scene]['control'] if scene in PROJECTS else data[scene]['transport']['source'],raw)
        ref,t,c=refs[scene]
        assert x['ref_sha']==ref
        eq(x['cy_ms'],t)
        for k,p in [('noise','noise'),('bias','bias'),('channel','worst')]:
            eq(x['cy_'+k],c[p+'_pct'])
        times=list(map(float,x['hot_ms'].split('|')))
        assert len(times)>=2
        eq(x['ms'],timing(times,scene))
        assert int(x['linear_ok'])==int(check_linear(x))
        results[scene,stage].append(x)
    assert set(results)==set(product(EXPECTED,trees))
    passed={}
    gates=csvrows('still-gates')
    assert len(gates)==len(results)
    lookup={}
    for z in gates:
        scene,stage=z['scene'],z['stage']
        rows=results[scene,stage]
        assert (scene,stage) not in lookup
        lookup[scene,stage]=z
        assert sorted(int(x['seed']) for x in rows)==sorted(EXPECTED[scene][1])
        assert len(rows)==int(z['seeds'])
        assert sum(check_linear(x) for x in rows)==int(z['n'])
        eq(z['neo_ms'],median(float(x['ms']) for x in rows))
        eq(z['cy_ms'],refs[scene][1])
        eq(z['hot_span'],spread([float(v) for x in rows for v in x['hot_ms'].split('|')]))
        for name in ('noise','bias','channel'):
            values=[abs(float(x[name])) for x in rows]
            eq(z[name],max(values))
            eq(z[name+'_span'],spread(values))
        if stage=='base' and z['n']==z['seeds'] and scene!='water':
            passed[scene]=z
        if z['parent']:
            prev=lookup[scene,z['parent']]
            delta=float(z['neo_ms'])-float(prev['neo_ms'])
            eq(z['delta_ms'],delta)
            assert int(z['slow'])==int(delta>max(float(prev['hot_span']),float(z['hot_span'])))
            worse=any(float(z[k])-float(prev[k])>max(float(z[k+'_span']),float(prev[k+'_span']))
                      for k in ('noise','bias','channel'))
            assert int(z['degraded'])==int(z['n']!=z['seeds'] or worse)
    qualified=csvrows('qualified')
    assert len(qualified)==len(passed) and set(passed)=={x['scene'] for x in qualified}
    shortlist=set()
    for x in qualified:
        key=x['scene']
        assert x['source']==trees['base'] and clean[x['owner']]==key
        z=passed[key]
        for k in ('neo_ms','cy_ms','channel','bias'):eq(x[k],z[k])
        ratio=float(z['cy_ms'])/float(z['neo_ms'])
        eq(x['ratio'],ratio)
        assert (x['admissible_for_review']=='yes')==(ratio>=1)
        if ratio>=1:shortlist.add(x['name'])
    assert {t.split('|')[1] for t in (R/'SHOWCASE.md').read_text().splitlines() if t.startswith('|') and '×' in t}==shortlist
    matrix=csvrows('matrix')
    assert len({(x['stage'],x['scope']) for x in matrix})==len(matrix)==160
    assert all(x['default']==('baseline' if x['stage']=='base' else 'pending') for x in matrix)
    assert {x['scope'] for x in matrix if x['stage']=='base' and x['result']=='本档通过'}==set(passed)
    qa=csvrows('physics')
    assert len(qa)==len({(x['stage'],x['profile'],x['device']) for x in qa})==24
    assert all((x['passed_45'],x['passed_6'])==('45','6') for x in qa)
    details=csvrows('physics-details')
    assert len(details)==1224
    for x in qa:
        for suite,n in [('common',45),('needle',6)]:
            group=[u for u in details if u['suite']==suite and all(x[k]==u[k] for k in ('device','profile','stage'))]
            assert len(group)==len(set(u['check'] for u in group))==n
            assert all(u['passed']=='True' and abs(float(u['value']))<=float(u['limit']) for u in group)
    costs=csvrows('costs')
    assert len(costs)==len({(x['scene'],x['stage']) for x in costs})==75
    for x in costs:
        a=lookup[x['scene'],x['stage']]
        eq(a['delta_ms'],x['delta_ms'])
        assert x['parent']==a['parent'] and x['slow']==a['slow']
        same=programs[x['stage']][x['engine']]==programs[x['parent']][x['engine']]
        assert x['same_engine']==str(same)
    for x in csvrows('junk-phases'):
        eq(sum(float(x[k]) for k in ('trace_ms','handoff_ms','post_ms')),x['total_ms'])
        eq(x['total_ms'],lookup['junk',x['stage']]['neo_ms'])
    films=csvrows('reel-variants')
    assert len(films)==len(csvrows('film-breakdown'))==7
    for x,y in zip(films,csvrows('film-breakdown'),strict=True):
        assert (x['owner'],x['tree'],'neoblender',programs[x['stage']]['neoblender']) in jobs
        assert x['stage']==y['stage'] and y['certified']=='False'
        assert x['frames']==y['frames']=='181' and x['spp']=='64'
        assert y['whole_frame_reuse']=='0' and int(y['temporal_history_pixels'])>0
        eq(x['ms'],y['wall_ms'])
        digest(x['sha'])
    assert not json.loads((R/'reel-results.json').read_text())['certified']
    assert all(z['excluded']=='True' for z in csvrows('reel-rgb-diagnostic'))
    assert all(len([z for z in matrix if z['scope']==scene])==16 for scene in set(x['scope'] for x in matrix))
    assert len({x['scope'] for x in matrix})==10
    assert sum(int(x['wait_s']) for x in leases)==2 and sum(int(x['lease_s']) for x in leases)==5640
    assert all(int(x['lease_s'])<=570 for x in leases)
    doc=(R/'REPORT.md').read_text()
    overview=(R/'OVERVIEW.md').read_text()
    panel=overview.split('|工程|数据来源|',1)[1].split('## 达标项',1)[0]
    assert panel.strip() in doc
    lines=[s for s in panel.splitlines() if s.startswith('|') and not s.startswith('|---')]
    assert len(lines)==14 and len({s.split('|')[1] for s in lines})==14
    for i,row in enumerate(lines):
        name,src,cy,ne,delta,ratio=row.split('|')[1:7]
        assert src==('R16' if i<10 else 'R14 F2')
        matches=[a for a in qualified if a['name']==name]
        if not matches:
            assert ratio=='无分'
        else:
            a,=matches
            assert src=='R16' and ratio==format(float(a['ratio']),'.3f')+'×'
            assert cy==format(float(a['cy_ms'])/1000,'.4f') and ne==format(float(a['neo_ms'])/1000,'.4f')
    assert len(lines)==sum('无分' in x for x in lines)+len(qualified)
    for file in R.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',file.read_text()):
            assert (R/link.split('#')[0]).is_file(),(file.name,link)
    print('PASS',len(leases),'leases,',len(clean),'clean,',sum(map(len,results.values())),
          'seed records,',len(gates),'matched stages,',len(matrix),'cells,',len(passed),
          'eligible,',len(shortlist),'not slower, 0 default promotions')

if __name__=='__main__': verify()

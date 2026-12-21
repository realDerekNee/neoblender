"""Portable R17 integrity and gate check. Does not replace a fresh Metal timing."""
from pathlib import Path
import statistics as stats, json, hashlib, math, csv, copy
root=Path(__file__).resolve().parent
def need(condition,thing):
    if not condition:raise ValueError(thing)
def rows(file):
    with (root/file).open(encoding='utf8') as f:return list(csv.DictReader(f))
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def energy(a):
    return all(math.isfinite(a[k]) for k in ('noise_pct','bias_pct','worst_pct')) and a['noise_pct']>=0 and len(a['rgb_pct'])==3 and max(abs(x) for x in a['rgb_pct'])==a['worst_pct'] and abs(a['bias_pct'])<=2 and a['worst_pct']<=3
def match(a,b):
    return energy(a) and energy(b) and a['noise_pct']<=b['noise_pct']
def lease_table(rows):
    last=0
    tickets={}
    for x in rows:
        first,take,stop=map(int,(x['request'],x['start'],x['end']))
        need(last<=first<=take<=stop and stop-take==int(x['lease_s']) and take-first==int(x['wait_s']) and stop-take<=570,x)
        last=stop
        if int(x['exit'])==0:
            need(x['owner'] and x['owner'] not in tickets,x)
            tickets[x['owner']]=x['label']
    return tickets
def tms(m,skip):
    need(len(m)==3 and all(math.isfinite(x) and x>0 for x in m),m)
    return stats.median(m[skip:])
def check(z,tickets,trees):
    need(tickets.get(z['owner'])==z['label'] and z['tree']==trees[z['tag']],z['scene'])
    need(z['binary']==json.loads((root/'builds'/(z['tag']+'.json')).read_text())['sha256'][z['engine']],'program')
    for k in ('ref','source','binary','control','output'):
        need(len(z[k])==64 and all(t in '0123456789abcdef' for t in z[k]),k)
    need(z['profile']=='scene' and z['metal'] and z['cycles_build']=='02f0899d78e3' and z['controls'] and z['clean'],'unverified controls')
    need(z['reference_spp']>z['cy_spp'],'reference')
    skip=int(z['engine']!='gpu_bench')
    if skip:
        need(z['cap']==12 and z['seed']==17431 and z['cy_spp']==32 and z['reference_spp']==512,'project')
    else:
        cap,cy={'phone_dark':(144,256),'speaker_light':(80,32),'perfume_glass':(320,512)}[z['scene']]
        need(z['cap']==cap and z['cy_spp']==cy and z['reference_spp']==8192,'product')
        need(0<z['actual']<=cap,'adaptive')
    need(z['cy_ms']==tms(z['cycles_times'],skip) and z['ms']==tms(z['times'],skip),'hot wall')
    need(z['numeric']==match(z['neo'],z['cycles']),'gate')
    return z['numeric']
def summary(records,tickets,trees):
    group={}
    for a in records:
        check(a,tickets,trees)
        group.setdefault((a['label'],a['scene'],a['tag']),[]).append(a)
    scores=[]
    for (label,scene,tag),items in group.items():
        first=items[0]
        seeds=[365,2027,7919] if first['engine']=='gpu_bench' else [17431]
        need(sorted(z['seed'] for z in items)==seeds,'incomplete seed set')
        for k in ('ref','source','binary','engine','control','tree','cycles_times','cycles','cy_spp','owner'):
            need(all(first[k]==z[k] for z in items),k)
        numeric=all(z['numeric'] for z in items)
        ms=stats.median(z['ms'] for z in items)
        quality=numeric and scene!='perfume_glass'
        scores.append(dict(label=label,scene=scene,tag=tag,owner=first['owner'],engine=first['engine'],
            ms=ms,cy_ms=first['cy_ms'],numeric=numeric,ratio=first['cy_ms']/ms if quality else None))
    return scores
def recheck():
    tickets=lease_table(rows('leases.csv'))
    trees={z['name']:z['tree'] for z in rows('stages.csv')}
    items=json.loads((root/'paired.json').read_text())
    derived=summary(items,tickets,trees)
    need(derived==json.loads((root/'recomputed.json').read_text()),'score table')
    for a in rows('physics17.csv'):
        need(trees[a['stage']]==a['tree'] and int(a['count'])==int(a['passed'])==(45 if a['suite']=='common' else 6),'physics')
    print(len(items),'draws',len(derived),'groups',len(tickets),'completed leases')
    return items,tickets,trees
def guard_tests(items,tickets,trees):
    base=next(a for a in items if a['numeric'] and a['engine']=='gpu_bench')
    count=0
    for key,value in [('owner','invalid'),('cycles_build','wrong'),('metal',False),('controls',False),('tree','empty'),
                      ('clean',False),('actual',0),('cap',0),('ms',0),('cy_ms',1),('source',''),('ref',''),('binary','0'*64),
                      ('times',[0,0,0]),('cycles_times',[2,2,float('nan')]),('reference_spp',32)]:
        z=copy.deepcopy(base)
        z[key]=value
        try:check(z,tickets,trees)
        except ValueError:count+=1
        else:raise AssertionError(key)
    for column in ['neo','cycles']:
        for key,bad in [('worst_pct',4.),('bias_pct',100.),('bias_pct',-100.),('noise_pct',float('inf')),('noise_pct',-1.)]:
            z=copy.deepcopy(base)
            z[column][key]=bad
            need(not match(z['neo'],z['cycles']),key)
            count+=1
    for batch in ([base],[base]*3):
        try:summary(batch,tickets,trees)
        except ValueError:count+=1
        else:raise AssertionError('seed')
    print(count,'negative cases rejected')
if __name__=='__main__':
    guard_tests(*recheck())

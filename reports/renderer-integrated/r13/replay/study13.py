"""One-scene paired GPU experiment. The alternate executable can never score as the baseline."""
import sys, os, pathlib, statistics, time
import lane13 as l
from frozen13 import verify
label=sys.argv[1]
assert label in ('direction','glasslook')
verify()
l.budget=309
l.eligible=l.eligibility()
l.write(dict(owner=l.owner,head=l.head,scene=label,exclusive=l.eligible,limit=l.budget),l.o/('lease-'+label+'.json'))
if not l.eligible:raise SystemExit(75)
phone=label=='direction'
l.name='phone_dark' if phone else 'perfume_glass'
l.saved=l.from_file(l.o,l.name)
l.ref_path=l.reference(l.name)
l.ref=l.load(l.ref_path/'common.npy')
l.disp=l.load(l.ref_path/'common.png')
l.cycap=256 if phone else 512
l.base=l.o/'stills'/(l.name+'-next')
l.require_budget(48)
ref=l.cycles()
baseline=l.binary
alt=l.root/'.integrate/directional13/gpu_bench'
assert l.digest(alt)=='715097351e0ee196f78f29146b0d2060b3040b7d5d34f8ab55a6b5e7aeee70ff'
control=l.read(l.o/'control/core-r145.json')['selected'][0]['environment']
for k in ['NB_CORE_NET','NB_CORE_AUX','NB_CORE_LOW_AUX','NB_CORE_OIDN_BATCH','NB_PHYSICS_REFERENCE','NB_GLASS_RESOLVE']:
    control.pop(k,None)
plain=l.base
candidate=l.o/'directional'/l.name
original=l.head
def run(kind,cap,s,seed,flags=None):
    l.require_budget(15+cap*.08)
    l.base,l.binary,l.head=(plain,baseline,original) if kind=='base' else (candidate,alt,original+'+directional')
    info=dict(control,NB_ADAPTIVE=s)
    if flags:info.update(flags)
    tag='auto'+str(s) if not flags else 'control'
    return l.neo(tag,cap,seed,info)
def mark(item):
    return l.passes(item['linear'],ref['linear'])
seeds=(365,2027,7919)
cap=128
s=.019 if phone else .025
results={'base':[],'candidate':[]}
for j,seed in enumerate(seeds):
    for kind in (('candidate','base') if j%2==0 else ('base','candidate')):
        l.log('variant',kind)
        results[kind].append(run(kind,cap,s,seed))
for kind,items in results.items():
    l.log('paired',kind,sum(map(mark,items)),'of',len(items),'median',statistics.median(x['row']['warm_ms'] for x in items))
# Same scene, strict and directional A/B. No extensions to the disjoint candidate arm.
if phone:
    for kind in ('base','candidate'):
        run(kind,32,0,365,dict(NB_PHYSICS_REFERENCE=1,NB_ADAPTIVE=0))
    if not all(map(mark,results['base'])):
        for cap,s in [(128,.017),(128,.015),(128,.012),(144,.017),(160,.014),(192,.012)]:
            for seed in seeds:
                if not mark(run('base',cap,s,seed)):break
            else:
                l.log('next complete',cap,s);break
else:
    # Independent of local masks, compare more uniform sampling to adaptive capture.
    for cap,s in [(160,.010),(240,.006),(256,0)]:
        run('base',cap,s,365)

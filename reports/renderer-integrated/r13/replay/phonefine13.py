"""First actual capture at the next threshold. Only after a refusal *before* any dispatch."""
import sys
from frozen13 import verify
import lane13 as l
verify()
assert sys.argv[1:]==[]
assert not (l.o/'lease-direction.json').exists() and not (l.o/'stills/phone_dark-next').exists()
assert 'BUSY no dispatch' in (l.o/'batch-direction.log').read_text()
l.budget=285
l.eligible=l.eligibility()
l.write(dict(owner=l.owner,head=l.head,scene='phonefine',exclusive=l.eligible,limit=l.budget),l.o/'lease-phonefine.json')
if not l.eligible:raise SystemExit(75)
key='phone_dark'
l.name=key
l.saved=l.from_file(l.o,key)
l.ref_path=l.reference(key)
l.ref=l.load(l.ref_path/'common.npy')
l.disp=l.load(l.ref_path/'common.png')
l.base=l.o/'stills'/(key+'-fine')
l.cycap=256
ctrl=l.cycles()
opts=l.read(l.o/'control/core-r145.json')['selected'][0]['environment']
for k in ['NB_CORE_NET','NB_CORE_AUX','NB_CORE_LOW_AUX','NB_CORE_OIDN_BATCH','NB_PHYSICS_REFERENCE','NB_GLASS_RESOLVE']:
    opts.pop(k,None)
for cap,s in [(128,.019),(128,.017),(128,.015),(128,.012),(144,.017),(160,.014),(192,.012)]:
    for seed in (365,2027,7919):
        l.require_budget(14+.08*cap)
        item=l.neo('auto'+str(s),cap,seed,dict(opts,NB_ADAPTIVE=s))
        if not l.passes(item['linear'],ctrl['linear']):break
    else:
        l.log('first complete',cap,s);break

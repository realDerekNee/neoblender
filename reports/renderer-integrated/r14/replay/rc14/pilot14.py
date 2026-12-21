"""Acquire single-scene, non-README pilots, never admission by the name of a .blend."""
import sys,shutil,time
import lane13 as l
import delivery13 as a
import frozen13
from release_policy import require_build
a.verify()
label=sys.argv[1]
if label not in a.FIRST+('phone_metal','phone_144','monster_graph','speaker_pixels') or label in a.BLIND or time.time()>=a.START:
    raise RuntimeError('unregistered pre-release test')
assert l.o==a.MARK and l.owner and l.api.LOCK.read_text().strip()==l.owner
l.budget=460 if label in ('junk','spring','classroom','monster') else 330
l.eligible=l.eligibility()
l.write(dict(owner=l.owner,head=l.head,scene=label,exclusive=l.eligible,limit=l.budget),l.o/('lease-'+label+'.json'))
if not l.eligible:raise SystemExit(75)
if label in ('speaker_light','speaker_pixels') and not (l.o/'references/speaker_light/receipt.json').exists():
    from speaker14 import prepare
    prepare()
if label=='speaker_pixels':
    a.product('speaker_light')
elif label=='phone_144':
    a.product('phone_dark',next_metal='144')
elif label=='phone_metal':
    a.product('phone_dark',next_metal=True)
elif label=='monster_graph':
    from delivery_large13 import run
    run(l,'monster',pilot=label)
elif label in a.RENDERERS:a.product(label)
else:
    if label not in ('junk','spring','monster','classroom'):raise ValueError(label)
    from delivery_large13 import run
    run(l,label)

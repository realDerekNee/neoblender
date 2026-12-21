"""Isolate a full new measurement after a lost client. Invoke the frozen capture and proof unmodified."""
import sys
from pathlib import Path
sys.path.insert(0,'.integrate/rr15')
import delivery13 as a

BASE=Path(__file__).resolve().parent
assert BASE==a.MARK.resolve()
original=a.DEST
first=a.receipts()
abort=first['water']
assert set(abort)=={'REQUEST','TAKE','owner'} and abort['owner']=='31231'
assert not (original/'water/quality.json').exists()
assert not a.exclusive('water')
assert any('  stale  ' in t and 'pid 31231 ' in t and 'rr15/delivery_start13.sh water' in t for t in (BASE.parents[2]/'.gpu-queue/log.txt').read_text().splitlines())
assert all('RETURN' in v for k,v in first.items() if k!='water')
assert 'film' in first
# Only the output directory changes. No tensor, scene, timings or completed stage is inherited.
a.DEST=BASE/'water-fresh'
if sys.argv[1:] == ['init']:
    if a.DEST.exists():raise RuntimeError('a second recovery is prohibited')
    a.setup()
    assert a.registry()==a.l.read(original/'registry.json')==a.l.read(a.DEST/'registry.json')
elif sys.argv[1:] == ['run']:
    assert a.DEST.exists() and not (a.DEST/'water').exists()
    assert set(a.receipts())=={'water'} and set(a.receipts()['water'])=={'REQUEST','TAKE','owner'}
    assert a.receipts()['water']['owner']==a.l.owner and a.l.owner!=abort['owner']
    a.run('water')
elif sys.argv[1:] == ['verify']:
    import delivery_report13 as r
    a.verify()
    a.bind()
    assert r.d==a.DEST and a.l.o==a.DEST
    assert set(a.receipts())=={'water'} and a.exclusive('water') and r.physical()
    assert a.l.read(original/'registry.json')==a.l.read(a.DEST/'registry.json')
    r.p.out=a.DEST
    verified=r.verdict('water')
    meta=dict(scene='water',head=a.f.FROZEN,owner=a.receipts()['water']['owner'],physical=True,
              certified=bool(verified),verified=verified,ratio=None)
    if verified:
        assert verified['owner']==meta['owner'] and verified['head']==meta['head']
        meta['ratio']=verified['cycles_ms']/verified['neo_ms']
    a.l.write(meta,a.DEST/'verified.json')
    print(meta)
else:raise SystemExit('init | run | verify')

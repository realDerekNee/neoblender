"""Mac mini film gate: new movie, contiguous Cycles chunks on separate FIFO leases."""
from common16 import *
import delivery_film13
label,_,action,stage=sys.argv[1:]
start(label)
bind(stage,'neoblender')
dest=r/'reel'/stage
src=dest/'v13'
mark=l.o
l.o=dest
if action=='first':
    src.mkdir(parents=True)
    shutil.copyfile(mark/'v13/film.nb',src/'film.nb')
    receipt=l.read(mark/'v13/source.json')
    assert all(l.digest(k)==v for k,v in receipt['inputs'].items())
    receipt.update(head=l.head,source_run=receipt['head'])
    l.write(receipt,src/'source.json')
    l.budget=345
    delivery_film13.run(l,False)
else:
    assert l.read(src/'source.json')['head']==l.head
    d=dest/'film'
    valid={p.split()[3] for p in (r/'queue.log').read_text().splitlines() if ' TAKE ' in p and any(' RETURN '+p.split()[2]+' 0' in s for s in (r/'queue.log').read_text().splitlines())}
    assert l.read(d/'temporal.json')['owner'] in valid
    rows=[l.read(p) for p in sorted(d.glob('cycles-*.json'))]
    idx=0
    for row in rows:
        assert row['owner'] in valid and row['head']==l.head
        assert row['first']==idx and row['stop']>idx and l.digest(row['movie'])==row['movie_sha']
        idx=row['stop']
    assert idx<=181
    l.budget=320
    if action=='next':
        assert idx<181
        delivery_film13.run(l,True)
    else:
        assert idx==181 and action=='ref'
        delivery_film13.references(l,label)

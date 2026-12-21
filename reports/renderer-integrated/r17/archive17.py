"""Store the signed-off metric and file digest before retiring our own large temporary arrays."""
from common17 import *
from receipts17 import q,good
for name in sys.argv[1:]:
    assert name in q and 'RETURN' in q[name]
    base=r/name
    assert base.parent==r
    for record in sorted(base.glob('*/record.json')):
        row=l.read(record)
        assert row['owner']==q[name]['owner']
        for f in record.parent.glob('*.f32'):
            assert row['raw']==l.digest(f)
            retire(f)
    for result in list(base.glob('post/result.json'))+list(base.glob('cycles/result.json')):
        rec=l.read(result)['result']
        if 'transport' in rec:
            ids={f"{row['spp']}-{row['seed']}.rgb":row['rgb_sha256'] for row in rec['rows']}
        else:
            ids={str(i)+'.rgb':x['sha'] for i,x in enumerate(rec['rows'])}
        for f in result.parent.glob('*.rgb'):
            assert ids[f.name]==l.digest(f)
            retire(f)
print('SSD free MiB',shutil.disk_usage(r).free//2**20)

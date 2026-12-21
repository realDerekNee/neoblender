"""The gate uses integer sums in half display levels, so no tolerance or rounding is implicit."""
import hashlib,csv,json,math
from pathlib import Path
root=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
spec=root/'windows19.json'
assert __debug__ and sha(spec)=='2bfc2c81ac504b3dccd69b5099fc0196d3427f1d8a8a64b85359dd20c8233f0e'
plan=read(spec)
subjects=plan['rois']
def check(g,rows):
    key=g['subject']
    expected={(seed,name):(x,y,w,h) for seed in plan['seeds'] for name,x,y,w,h in subjects[key]['boxes']}
    seen=set()
    ticket=g['ticket']
    assert g['roi_sha']==sha(spec)
    for z in rows:
        assert all(str(z[k])==str(g[k]) for k in ['round','subject','variant','ticket','label'])
        ij=(int(z['seed']),z['box'])
        assert ij in expected and ij not in seen
        seen.add(ij)
        x,y,w,h=expected[ij]
        assert (x,y,w,h)==tuple(int(z[k]) for k in ['x','y','w','h'])
        for col in ['neo','cy']:
            value=int(z[col+'_sum2'])
            assert 0<=value<=2*w*h*3*255
            assert float(z[col+'_mae'])==value/(2*w*h*3)
        assert str(z['pass'])==str(int(z['neo_sum2'])<=int(z['cy_sum2']))
        assert all(len(z[k])==64 for k in ['neo_hash','cy_hash','ref1_hash','ref2_hash','reference']) and len(z['tree'])==40
    assert len({(z['ref1_hash'],z['ref2_hash'],z['reference'],z['tree']) for z in rows})<=1
    return len(seen)==len(expected)==8 and all(str(z['pass'])=='True' for z in rows)
def verified():
    with (root/'detail-boxes.csv').open() as file:boxes=list(csv.DictReader(file))
    with (root/'detail-results.csv').open() as file:results=list(csv.DictReader(file))
    index={}
    for t in results:
        k=(int(t['round']),t['variant'])
        assert k not in index
        rows=[z for z in boxes if (int(z['round']),z['variant'])==k]
        assert len(rows)==int(t['count']) and sum(z['pass']=='True' for z in rows)==int(t['passes'])
        ok=check(t,rows)
        assert str(ok)==t['detail_ok']
        assert t['panel_sha']==sha(root/t['panel'])
        if t['round']=='19':
            d=root/'evidence'/t['label']
            receipt=read(d/'manifest.json')
            assert receipt['owner']==t['ticket'] and receipt['rc']==int(t['rc'])
            hashes={s:h for s,n,h in receipt['files']}
            for z in rows:
                i=plan['seeds'].index(int(z['seed']))+1
                q=read(d/f'quality-{i}.json')
                assert q['tree']==z['tree'] and q['reference']==z['reference'] and q['owner']==t['ticket']
                assert hashes[f"cycles{i}/32-{z['seed']}.png"]==z['cy_hash']
                assert hashes[f"post{i}/{z['frame']}.png"]==z['neo_hash']
        assert str(ok and t['rc']=='0' and t['linear']=='True' and t['role']=='main')==t['eligible']
        index[k]=t
    assert len(boxes)==sum(int(t['count']) for t in results)
    assert {(v,k) for v in (18,19) for k in subjects} <= index.keys()
    return index
if __name__=='__main__':print([(k,v['eligible']) for k,v in verified().items()])

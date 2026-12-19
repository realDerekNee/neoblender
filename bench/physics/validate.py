"""Check evidence integrity. A complete audit can contain failed physical checks."""
from analysis import *
from ledger import save as write
from scipy.integrate import dblquad
import hashlib
def check():
    a=rect(.21,-.1,-1,1,-1,1,2)
    b=dblquad(lambda y,x:4/pi/(4+(x-.21)**2+(y+.1)**2)**2,-1,1,-1,1)[0]
    assert abs(a-b)<1e-10
    assert 0<truth('port2').min() and (truth('virtual')>=-1e-12).all()
    assert len(list((work/'sharp/renderer-caustics').glob('port60_*.f32')))==3
    rows=list(csv.DictReader(open(work/'checks.csv')))
    manifest=[]
    for f in sorted(work.glob('*/*/inputs.json')):
        d=f.parent
        n=d.name
        tag=d.parent.name
        counts=json.loads(f.read_text())['cases']
        logs=[json.loads(line) for line in (d/'data.jsonl').read_text().splitlines()]
        rendered=[x for x in logs if 'name' in x]
        assert len(counts)==len(rendered)
        assert len(logs)-len(rendered)==24
        for x in rendered:
            k=x['name']
            c=counts[k]
            assert x['device']==('cpu' if tag=='cpu' else 'metal')
            assert x['spp']==c['spp'] and x['seed']==c['seed']
            out=d/(k+'.f32')
            assert out.stat().st_size==c['h']*c['w']*12
            manifest.append(dict(run=tag,probe=n,source=(d/'revision.txt').read_text().strip(),
                    patch='8e5dc4d..bb17d29' if n=='rebased-core' else '',**x,
                    width=c['w'],height=c['h'],sha256=hashlib.sha256(out.read_bytes()).hexdigest()))
    write('renders.csv',manifest)
    for k,old,fix in [('cpu','core','fixed-core'),('metal','renderer-core','fixed-core'),
                      ('cpu','renderer-core','rebased-core'),('metal','head-control','rebased-core')]:
        changed=[]
        for f in (work/k/old).glob('*.f32'):
            if f.read_bytes()!=(work/k/fix/f.name).read_bytes(): changed.append(f.stem)
        print(k,old,'->',fix,sorted(changed))
        assert set(changed)=={'millimeters1','clearChannel','matched'}
        tests=[r for r in rows if r['branch']==fix and r['run']==k and r['check'] in changed]
        assert len(tests)==3 and all(t['passed']=='True' for t in tests)
    for n in ('video-denoise','video-10x','radius0'):
        log=(work/'motion'/n/'log').read_text()
        assert 'cpu_frames: 0' in log
        for tag in ('still','reference'):
            assert np.array_equal(movie(n,tag),movie('video-10x',tag))
    print(len(manifest),'images,',len(rows),'checks. Data checks complete.')
if __name__=='__main__': check()

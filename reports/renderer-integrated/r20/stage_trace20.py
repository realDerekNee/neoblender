"""Historic stage decomposition, never a ratio and never a substitute for a missing pair."""
import json,hashlib,csv,statistics,subprocess
from pathlib import Path
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def file(d,k):
    f=d/k
    digest,=[h for p,n,h in read(d/'manifest.json')['files'] if p==k]
    assert sha(f)==digest
    return read(f)
rows=[]
for label in ['monsterC','classC','junkC','loneC','barcaC']:
    memo={}
    for name in ['r19','r20']:
        d=r.parent/name/'evidence'/label
        meta=file(d,'input.json')
        for i in (1,2):
            if not (d/f'post{i}/result.json').exists():continue
            post=file(d,f'post{i}/result.json')['result']
            tr=post['trace']
            key=(tr['effective_controls'],tr['seed'],meta['source']['sha256'],tr['spp'],tr['width'],tr['height'])
            if name=='r19':memo[i]=key
            else:assert key==memo[i]
            m=lambda k:statistics.median(tr[k][1:])
            row=dict(round=name,scene=label,tree=meta['tree'],ticket=meta['owner'],excluded=bool(read(d/'manifest.json')['rc']),
                     seed=tr['seed'],depth=tr['effective_controls'][0][0],spp=tr['spp'],group=tr['sample_group'],stages=tr['stages'],
                     trace_ms=m('trace_ms'),denoise_ms=m('denoise_ms'),target_ms=tr.get('wave_target_ms',''))
            rows.append(row)
with (r/'transport-history.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
for lab in ('monsterC','junkC'):
    for rr in ('r19','r20'):
        b=[a for a in rows if a['round']==rr and a['scene']==lab]
        assert len(b)==2 and not any(x['excluded'] for x in b)
        print(rr,lab,b[0]['depth'],b[0]['group'],b[0]['stages'],round(statistics.mean(a['trace_ms'] for a in b),2))
stages={q['name']:q['tree'] for q in csv.DictReader((r/'stages.csv').open())}
for prev,now in [('sc32fae3','sca81012'),('hard893a65','hardcc2506')]:
    q='crates/neoblender-render/src/huge/instanced/pipeline.rs'
    src=lambda key:subprocess.check_output(['git','show',stages[key]+':'+q]).decode()
    assert '(4.0..=12.).contains(&depth)' in src(prev)
    assert '&& depth >= 4.0' in src(now)
    if now=='sca81012':
        assert 'const MAX_QUEUED_DEPTH: usize = 12;' in src(now)
    else:
        assert 'fn queued_depth(scattering: bool)' in src(now) and 'else {\n        12\n    }' in src(now)
    print(now,'verified 12 queued surface levels, original depth retained')

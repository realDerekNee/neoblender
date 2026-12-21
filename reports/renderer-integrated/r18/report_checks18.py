"""Gate published rows, quality evidence and scratch ownership at closeout."""
import hashlib,sys,re,csv,json,statistics,subprocess as sp,shutil
from pathlib import Path
r=Path(__file__).resolve().parent
e=r/'evidence'
w=Path('.integrate/rr18')
def read(f):return json.loads(f.read_bytes())
def table(path):return list(csv.DictReader(path.open()))
assert __debug__ and shutil.disk_usage(r).free>4*2**30
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def git(*args):return sp.check_output(['git',*args]).decode().strip()
assert git('branch','--show-current')=='explore/renderer-integrated'
base=(r/'base.txt').read_text().strip()
assert all(x.startswith('reports/renderer-integrated/r18/') for x in git('diff','--name-only',base,'HEAD').splitlines())
ancestors=table(r/'ancestry.csv')
assert len(ancestors)>=39 and all(t['ancestor']=='yes' and t['checked_at']==base for t in ancestors)
for a in ancestors:assert not git('merge-base','--is-ancestor',a['integrated'],'HEAD')
rows=table(r/'matrix.csv')
assert len(rows)==14 and len(set(x['name'] for x in rows))==14
reg=[x for x in rows if x['suite']=='internal']
assert len(reg)==10
owner={x['label']:x for x in table(r/'incidents.csv')}
tickets=list(owner.values())
assert all(int(a['end'])<=int(b['start']) for a,b in zip(tickets,tickets[1:]))
assert all(t['ticket'] and 0<=int(t['held_s'])<=570 for t in tickets)
assert len(set(t['ticket'] for t in tickets))==len(tickets)
main=read(r/'builds/candidate.json')['tree']
for x in rows:
    if not x['speedup']:
        assert x['disposition']=='unscored' and not x['to_10x_ms']
        continue
    assert x['tree']==main and x['complete']==x['linear_ok']=='True'
    assert x['scene'] in ('phone','speaker','lone-monk','barcelona-pavilion','racing-car','junk')
    assert float(x['cycles_ms'])/float(x['neo_ms'])==float(x['speedup'])
    t=owner[x['label']]
    assert t['ticket']==x['ticket'] and t['rc']=='0'
    assert float(x['noise_neo'])<=float(x['noise_cycles'])
    for k in ('neo','cycles'):
        assert float(x['abs_'+k])<=2 and float(x['rgb_'+k])<=3
testchecks=[]
for device in ('metalC','cpuC'):
    assert owner[device]['rc']=='0'
    for role in ['physics','product']:
        for key,n in [('common',45),('needle',6)]:
            f=e/device/f'candidate-{role}-{key}.csv'
            q=table(f)
            assert len(q)==n and all(z['passed']=='True' for z in q)
            testchecks.append(dict(hardware=device,role=role,checks=key,pass_count=n,sha256=sha(f)))
host=read(e/'qaPass/suites.json')
assert all(z['rc']==0 and z['skipped']==0 for z in host) and owner['qaPass']['rc']=='0'
tests=e/'allC/qa/workspace.log'
cargo=[tuple(map(int,x)) for x in re.findall(r'test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out',tests.read_text())]
counts=list(map(sum,zip(*cargo)))
assert counts==[758,1,56,0] and 'test tests::gpu_matches_cpu_batched_animation ... FAILED' in tests.read_text()
assert all(z['default']=='off' for z in table(r/'admission.csv'))
assert not git('diff','--name-only','362d9d26',read(r/'builds/up362.json')['tree'],'--','bench/huge')
assert not any(f.is_dir() or f.suffix not in ['.png'] for f in (w/'tmp').iterdir())
assert not any(f.suffix.lower() in {'.f32','.oidn','.albedo','.raw','.rgb','.exr','.npy','.aov','.npz','.mp4','.normal','.rgba','.film'} for f in r.rglob('*'))
verified=dict(base=base,tree=main,ancestry=len(ancestors),internal=sum(bool(x['speedup']) for x in reg),
              eligible=sum(bool(x['speedup']) for x in rows),faster=sum(x['disposition']=='faster' for x in rows),
              geomean=None,worst_ratio=None,promoted=0,host=sum(z['count'] for z in host),cargo=counts,
              physical=testchecks,tickets=len(tickets),nonzero_returns=sum(int(t['rc'])!=0 for t in tickets),
              max_s=max(int(t['held_s']) for t in tickets),wait_s=sum(int(t['wait_s']) for t in tickets),
              held_s=sum(int(t['held_s']) for t in tickets),buffers=sum(int(t['buffers']) for t in tickets),
              released_bytes=sum(int(t['released_bytes']) for t in tickets),remaining_score_buffers=0)
assert verified['internal']<10
(r/'verified.json').write_text(json.dumps(verified,indent=2)+'\n')
print({k:v for k,v in verified.items() if k not in ['physical','tree','base']})

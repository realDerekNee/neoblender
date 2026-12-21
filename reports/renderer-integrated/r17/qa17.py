"""Summarize the baseline, unfiltered candidate and isolated CPU correction separately."""
from receipts17 import *
qa=r/'qa'
def body(f):return f.read_text(errors='replace')
def rust(src):
    matches=re.findall(r'test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out',src)
    return [sum(map(int,x)) for x in zip(*matches)] if matches else []
def python(src):
    return [sum(map(int,re.findall(r'(?m)^Ran (\d+) test',src))),sum(map(int,re.findall('skipped=(\\d+)',src)))]
rows=[]
for f in sorted(qa.glob('*.log')):
    t=body(f)
    msgs=re.findall(r'(?m)^(?:GPU window diverges|[a-z]+ frame \d+ direct=|FAIL: |ERROR: ).{0,123}',t)
    rows.append(dict(name=f.stem,sha256=sha(f),marked=f.with_suffix('.ok').exists(),rust=rust(t),python=python(t),error=' / '.join(msgs)))
table(rows,r/'qa-checks.csv')
proof=[]
for d in ('cpuQ','cpuAux','metalQ'):
    for f in sorted((r/d).glob('*.csv')):
        if not re.fullmatch('[a-z]+-(physics|product)-(common|needle)',f.stem):continue
        tag,profile,group=f.stem.split('-')
        values=list(csv.DictReader(f.open()))
        probe=read(r/'builds'/('physical-'+tag+'.json'))
        assert probe['tree']==trees[tag]
        assert len(values)==(45 if group=='common' else 6)
        if d=='metalQ':assert q[d]['rc']==0
        key='passed'
        assert all(str(a[key]).lower() in ('true','1') for a in values), values[0]
        proof.append(dict(stage=tag,device=d,tier=profile,suite=group,count=len(values),passed=len(values),tree=trees[tag],csv=sha(f)))
assert len(proof)==40
table(proof,r/'physics17.csv')
print('physics',len(proof),sum(z['count'] for z in proof))
for key in ('r1-clean-workspace','r1-cpu-workspace','r1-cpu-complete','r1-drain','r1-python','workspace','python-recheck','render-cpucheck','metal-correctness','workspace-cpucheck','huge-native-host'):
    for a in rows:
        if a['name']==key:print(key,a['rust'],a['python'],a['error'][:80])

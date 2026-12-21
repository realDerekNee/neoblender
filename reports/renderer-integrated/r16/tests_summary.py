"""Verify pass counts from the unfiltered run and the retries of affected fixtures."""
import re,csv,json,hashlib
from pathlib import Path
r=Path(__file__).resolve().parent
qa=r/'qa'
def log(n):return (qa/(n+'.log')).read_text(errors='replace')
totals=[sum(map(int,x)) for x in zip(*re.findall(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out',log('workspace')))]
assert totals==[743,0,54,0] and (qa/'workspace.ok').exists()
py={}
for fn,pop in [('python-final',('core','caustics','integrated','huge','v9')),('final-python',()),('huge-native-all',())]:
 s=log(fn)
 if fn=='huge-native-all':s='bench/huge\n'+s
 s=s.replace('Ran 1 test in','Ran 1 tests in')
 for m in re.finditer(r'^Ran (\d+) tests in [^\n]+\n\n(OK|FAILED)',s,re.M):
    prior=[x for x in s[:m.start()].splitlines() if re.fullmatch(r'(bench|reports)/[a-zA-Z\d_/\-]+',x)]
    name=prior[-1] if prior else ''
    if name=='bench/integrated' and m[1]=='1':name='bench/volume/sampling_test.py'
    if m[2]=='OK' and name.rsplit('/',1)[-1] not in pop:py[name]=int(m[1])
assert len(py)==15 and py['bench/huge']==108,py
checks=sorted(p.stem for p in qa.glob('*.ok'))
assert len(checks)==18
data=[]
for platform,d in [('cpu','cpuQ'),('metal','metalQ')]:
 for stage in ('base','transmission','normal','glass-test','cpu','coverage'):
    for profile in ('product','physics'):
        row=[platform,stage,profile]
        for tag,n in [('common',45),('needle',6)]:
            file=r/d/f'{stage}-{profile}-{tag}.csv'
            results=list(csv.DictReader(file.open()))
            assert len(set(z['check'] for z in results))==len(results)==n and all(z['passed']=='True' for z in results)
            row.append(n)
        data.append(row)
with (r/'physics.csv').open('w') as f:
    c=csv.writer(f,lineterminator='\n')
    c.writerow(['device','stage','profile','passed_45','passed_6']);c.writerows(data)
summary=dict(workspace=totals,python=py,python_passed=sum(py.values()),additional=checks,physics_sets=len(data))
(r/'test-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Rust',totals,'python',sum(py.values()),'physics',len(data))

rows=[]
for dev,stage,mode,_,_ in data:
    for tag in ('common','needle'):
        p=r/(dev+'Q')/f'{stage}-{mode}-{tag}.csv'
        for z in csv.DictReader(p.open()):
            assert z['run']==dev+'Q' and z['branch']==f'{stage}-{mode}'
            rows.append(dict(device=dev,stage=stage,profile=mode,suite=tag,check=z['check'],value=z['value'],limit=z['limit'],
                    unit=z['unit'],passed=z['passed'],source_sha=hashlib.sha256(p.read_bytes()).hexdigest()))
assert len(rows)==24*(45+6)
with (r/'physics-details.csv').open('w') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
with (r/'qa-files.csv').open('w') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow(['file','success_marker','sha256'])
    for p in sorted(qa.glob('*.log')):
        out.writerow([p.name,(qa/(p.stem+'.ok')).exists(),hashlib.sha256(p.read_bytes()).hexdigest()])

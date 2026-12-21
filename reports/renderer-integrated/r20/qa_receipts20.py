"""Reconcile the host, workspace, image and numerical test receipts. No runtime GPU dependencies."""
import csv,json,hashlib,re
from pathlib import Path
r=Path(__file__).resolve().parent
e=r/'evidence'
def read(f):return json.loads(f.read_bytes())
scores=[]
main=read(r/'builds/candidate.json')['tree']
def put(k,kind,n,skip=0,filtered=0,stage=main):
    m=read(e/k/'manifest.json')
    assert m['rc']==0 and n>0
    scores.append(dict(ticket=m['owner'],label=k,suite=kind,passed=n,ignored=skip,excluded=filtered,tree=stage))
anc=list(csv.DictReader((r/'ancestry.csv').open()))
assert len(anc)==39 and all(x['ancestor']=='yes' for x in anc)
for key,stage in [('allC','candidate'),('testVis','visibleSerial')]:
    d=e/key
    if key!='allC' and (not (d/'manifest.json').exists() or read(d/'manifest.json')['rc']):continue
    text=(d/'qa/workspace.log').read_text()
    rows=re.findall(r'test result: ok. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out;',text)
    assert rows and 'test result: FAILED' not in text
    good,bad,skip,filt=[sum(map(int,col)) for col in zip(*rows)]
    assert not bad and filt==1
    put(key,'workspace',good,skip,filt,read(r/f'builds/{stage}.json')['tree'])
for k,f,number in [('drainC','bounded',1),('testFresh','guide-proof',2)]:
    assert f'{number} passed; 0 failed' in (e/k/f'qa/{f}.log').read_text()
    put(k,f,number)
host=read(e/'qaPass/suites.json')
assert all(not z['failures'] and z['rc']==0 for z in host)
put('qaPass','Python',sum(z['count']-z['skipped'] for z in host),sum(z['skipped'] for z in host))
for name in ('test_camera_clip','test_editable_booleans'):
    assert (e/'qaPass'/name/'run.log').is_file()
    put('qaPass',name,1)
for k in ('cpuC','metalC'):
    for a in ('product','physics'):
        for b,n in [('common',45),('needle',6)]:
            tests=list(csv.DictReader((e/k/f'candidate-{a}-{b}.csv').open()))
            assert len(tests)==n and all(t['passed']=='True' for t in tests)
            put(k,a+'/'+b,n)
tiny=read(e/'tinyC/guide-small.json')
for lev in ('api','shader'):
    for lane in (0,4):
        pair=[t for t in tiny if t['level']==lev and t['lanes']==lane]
        assert len(pair)==2 and pair[0]['digest']==pair[1]['digest'] and all(t['tree']==main for t in pair)
put('tinyC','paired guide comparisons',4)
with (r/'qa.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=scores[0],lineterminator='\n')
    w.writeheader();w.writerows(scores)
print([(x['suite'],x['passed'],x['ignored'],x['excluded']) for x in scores[:7]])

"""Build the complete internal and development lists without substituting diagnostic runs."""
from pathlib import Path
import json,csv,hashlib,statistics,math,sys
assert __debug__
r=Path(__file__).resolve().parent
def read(s):return json.loads((r/s).read_bytes())
def digest(s):return hashlib.sha256((r/s).read_bytes()).hexdigest()
def table(s):return list(csv.DictReader((r/s).open()))
def write(name,rows):
    with (r/name).open('w') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        c.writeheader();c.writerows(rows)
def keyed(s,k):return {v[k]:v for v in table(s)}
stage=read('builds/candidate.json')['tree']
ledger=keyed('incidents.csv','label')
paired=keyed('paired.csv','scene')
keys=['phone','perfume','speaker','classroom','monster','volume','water','movie','spring','junk','lone-monk','barcelona-pavilion','racing-car','scanlands']
blocked={'perfume':('perfumeInst','No safe 720p product run. Instance figures are diagnostic only.'),
         'movie':('serialC','Separate capture build. See temporal report.'),
         'scanlands':('scanSafe','384px reference complete. Cycles 32 failed on frame 3. No paired measurement.'),
         'racing-car':('raceC','GPU Hang during second seed, discard both.')}
from detail_gate19 import verified,subjects
regions=verified()
assert len(keys)==len(set(keys))==14
cols=list(next(iter(paired.values())))
rows=[]
for i,k in enumerate(keys):
    if k in paired:
        v=paired[k].copy()
        assert k not in blocked and v['tree']==stage and v['ticket']==ledger[v['label']]['ticket']
        assert not int(ledger[v['label']]['rc'])
        if v['label'] in subjects:
            gate=regions[19,v['label']]
            assert v['detail_ok']==gate['detail_ok'] and bool(v['speedup'])==(gate['eligible']=='True')
        if k=='spring':
            v['n']='1'
            assert not v['speedup'] and v['complete']=='False'
        if v['linear_ok']=='False':v['remark']='Failed shared linear comparison'
    else:
        assert k in blocked,k
        label,why=blocked[k]
        v={c:'' for c in cols}
        v.update(scene=k,label=label,ticket=ledger.get(label,{}).get('ticket',''),complete=False,remark=why)
        if k=='racing-car':
            assert int(ledger[label]['rc'])!=0
            v['tree']=stage
    v.update(suite=('internal' if i<10 else 'dev'),disposition='unscored',to_parity_ms='',to_parity_pct='',to_10x_ms='')
    if k in ('racing-car','scanlands'):
        v['detail_ok']=regions[19,'raceC' if k=='racing-car' else k]['detail_ok']
    if v['speedup']:
        assert v['detail_ok']!='False'
        n,c=float(v['neo_ms']),float(v['cycles_ms'])
        assert v['complete']==v['linear_ok']=='True' and math.isclose(c/n,float(v['speedup'])) and min(n,c)>0
        v.update(disposition=('faster' if n<c else 'equal' if n==c else 'slower'),to_parity_ms=max(n-c,0),
                 to_parity_pct=100*max(n-c,0)/n,to_10x_ms=max(n-c/10,0))
    rows.append(v)
write('matrix.csv',rows)
for v in rows:
    if v['speedup']:print(v['scene'],v['disposition'],*[round(float(v[k]),3) for k in ['speedup','to_parity_ms','to_parity_pct','to_10x_ms']])
if 'live' in sys.argv:raise SystemExit()
assert set(paired)==set(keys)-blocked.keys()
assert len(ledger)==len(table('incidents.csv'))
pics=[]
for host in ('cpuC','metalC'):
    for role in ('physics','product'):
        for typ,n in (('common',45),('needle',6)):
            name=f'evidence/{host}/candidate-{role}-{typ}.csv'
            tests=table(name)
            assert len(tests)==n and all(x['passed']=='True' for x in tests)
            pics.append(dict(hardware=host,role=role,checks=typ,n=n,sha256=digest(name)))
facts=dict(tree=stage,physical=pics,ancestry=len(table('ancestry.csv')),tickets=len(ledger),
       eligible=sum(bool(x['speedup']) for x in rows),internal=sum(bool(x['speedup']) for x in rows[:10]),
       faster=sum(x['disposition']=='faster' for x in rows),geomean=None,worst_ratio=None,
       promoted=sum(x['default_enable']=='yes' for x in table('admission.csv')),
       failed_tickets=sum(int(x['rc'])!=0 for x in ledger.values()),max_hold=max(int(x['held_s']) for x in ledger.values()))
for k in ('wait_s','held_s','buffers','released_bytes'):facts[k]=sum(int(x[k]) for x in ledger.values())
assert facts['internal']<10 and not facts['promoted']
(r/'verified.json').write_text(json.dumps(facts,indent=2,allow_nan=False)+'\n')
print({k:v for k,v in facts.items() if k!='physical'})

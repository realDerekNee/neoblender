"""Export a complete fourteen-scene verdict, independent of whether a timed pair exists."""
from pathlib import Path
import csv,json,statistics as st,sys,math
r=Path(__file__).resolve().parent
def rows(name):return list(csv.DictReader((r/name).open()))
def read(name):return json.loads((r/name).read_bytes())
def keep(name,value):
    if 'check' in sys.argv:assert (r/name).read_text()==value,name
    else:(r/name).write_text(value)
labels={'phone':'phonePair','perfume':'perfumeRaw','speaker':'speakerPair','classroom':'classC','monster':'monsterC',
    'volume':'volumeOnce','water':'waterShort','animation':'motionAB','spring':'springSafe','junk':'junkC',
    'lone-monk':'loneC','barcelona-pavilion':'barcaC','racing-car':'raceC','scanlands':'scanRefTiles'}
assert __debug__ and len(labels)==14
controls={'scanlands':'scanNeo','perfume':'glassOnly','spring':'springNeo','classroom':'classRaw'}
base=read('builds/candidate.json')['tree']
tickets={a['label']:a for a in rows('incidents.csv')}
direct={a['scene']:a for a in rows('paired.csv')}
assert set(direct)<=set(labels) and len(direct)==len(rows('paired.csv'))
diagnostics={a['label']:a for a in rows('diagnostics.csv') if a['label'] in ('raceC','scanSafe')}
assert all(not x['speedup'] for x in rows('diagnostics.csv'))
table=[]
for i,(key,label) in enumerate(labels.items()):
    ticket=tickets.get(label)
    d=direct.get(key)
    marker='absent'
    if ticket:
        if int(ticket['rc']):marker='invalid-ticket'
        else:marker='diagnostic-only'
    status=dict(scene=key,category='internal' if i<10 else 'development',label=label,main=base,
        ticket=ticket['ticket'] if ticket else '',rc=ticket['rc'] if ticket else '',diagnostic=controls.get(key,''),
        cycles_ms='',neo_ms='',delta_ms='',speedup='',gap_to_parity_ms='',gap_to_ten_ms='',detail='',status=marker)
    if d:
        assert d['label']==label and ticket and int(ticket['rc'])==0 and d['tree']==base and ticket['ticket']==d['ticket']
        c,n=float(d['cycles_ms']),float(d['neo_ms'])
        status.update(cycles_ms=c,neo_ms=n,delta_ms=n-c,status='unqualified')
        if d['speedup']:
            assert d['complete']==d['linear_ok']=='True' and d['detail_ok']!='False'
            assert abs(float(d['speedup'])-c/n)<1.e-10
            status.update(speedup=c/n,gap_to_parity_ms=max(n-c,0),gap_to_ten_ms=max(n-c/10,0),
                          status='qualified-faster' if n<c else 'qualified-no-faster')
    if label in diagnostics:
        assert diagnostics[label]['tree']!=base and key not in direct
        status['diagnostic']=label
    pane=r/f'detail-{label}.json'
    if pane.is_file() and i>=10:
        z=read(pane)
        assert z['scene']==key
        status['detail']=str(z['local_pass'])+'/'+str(z['count'])
        if status['speedup']:assert z['gate'] and z['complete']
    if i>=10 and status['speedup']:assert status['detail']
    table.append(status)
import io
f=io.StringIO()
c=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
c.writeheader();c.writerows(table)
keep('fourteen.csv',f.getvalue())
scores=[x for x in table if x['speedup']]
internal=[x for x in table[:10] if x['speedup']]
leases=list(tickets.values())
totals=dict(main=base,external=4,internal_pass=len(internal),qualified=len(scores),wins=sum(x['speedup']>1 for x in scores),
    releases=sum(int(x['released_bytes']) for x in leases),tickets=len(leases),bad=sum(int(x['rc'])!=0 for x in leases),
    held=sum(int(x['held_s']) for x in leases),wait=sum(int(x['wait_s']) for x in leases),
    longest=max(int(x['held_s']) for x in leases),geo=None,worst=None)
if len(internal)==10:
    speeds=[x['speedup'] for x in internal]
    totals.update(geo=st.geometric_mean(speeds),worst=min(speeds))
keep('overview.json',json.dumps(totals,indent=2)+'\n')
print(totals)

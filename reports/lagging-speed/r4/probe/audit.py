"""Filter the worker ledger, verifying first/last samples, active overlap and single leases."""
from collections import defaultdict
from datetime import datetime,timedelta,timezone
from tables import D,R,save
import json,sys,csv,re
def audit():
    events=defaultdict(list)
    for s in (D/'receipts.jsonl').read_text().splitlines():
        v=json.loads(s)
        events[v['ticket']].append(v)
    with (R/'frames.csv').open() as f:frames=list(csv.DictReader(f))
    used={f['ticket'] for f in frames}
    elapsed={a[2]:float(a[3]) for line in (D/'tickets.log').read_text().splitlines()
        if len(a:=line.split()[1:])>4 and a[1]=='end' and re.fullmatch(r'[0-9.]+',a[3])}
    leased={}
    receipts={}
    for line in (D/'tickets.log').read_text().splitlines():
        _,pid,phase,note=line.split(' ',3)
        if phase=='take':
            leased[pid]=note.split()[0]
        if phase in ('exit','reject') and pid in leased:
            receipts[leased[pid]]=phase+' '+note
    zone=timezone(timedelta(hours=8))
    when=lambda e:datetime.fromtimestamp(e['t'],zone).isoformat(timespec='milliseconds')
    vs=[]
    for key,ev in events.items():
        if key not in elapsed and key not in used:continue
        assert ev[0]['phase']=='start'
        closing,=[e for e in ev if e['phase']=='end']
        clean=all(not e['other'] for e in ev)
        passed=clean and [e['phase'] for e in ev]==['start','end','accept']
        if key in used:
            assert passed and receipts.get(key)=='exit 0 during [] end []',(key,receipts.get(key))
        assert key in elapsed and 0<elapsed[key]<600
        stat='accepted' if passed else 'rejected'
        if key=='79268-0':
            assert key not in used
            stat='excluded - missing linked libraries'
        if ev[0]['label'].endswith('build fc') and key not in used:stat='see build log'
        vs.append(dict(ticket=key,activity=ev[0]['label'].split('/',1)[1],
            start=when(ev[0]),end=when(closing),held_seconds=elapsed[key],
            other_start=json.dumps(ev[0]['other']),other_during=json.dumps([q for x in ev if x['phase']=='during' for q in x['other']]),other_end=json.dumps(closing['other']),
            outcome=stat,scored=key in used,worker_receipt=receipts.get(key,'')))
    save('leases',vs)
    assert {v['ticket'] for v in vs if v['scored']}==used
    print('scored tickets',len(used),'all',len(vs),'max hold',max(v['held_seconds'] for v in vs),'rejected',[(v['ticket'],v['activity']) for v in vs if v['outcome']=='rejected'])
if __name__=='__main__':audit()

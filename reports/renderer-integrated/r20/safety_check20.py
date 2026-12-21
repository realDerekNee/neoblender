"""Separate command owners from innocent victims, and lease qualification from cold counter reads."""
import csv,sys,hashlib,re,json,statistics,datetime
from pathlib import Path
from zoneinfo import ZoneInfo
r=Path(__file__).resolve().parent
def load(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def csvwrite(path,rows):
    if 'check' in sys.argv:
        assert list(csv.DictReader(path.open()))==[{k:str(v) for k,v in a.items()} for a in rows]
        return
    with path.open('w') as fd:
        z=csv.DictWriter(fd,fieldnames=list(rows[0]),lineterminator='\n');z.writeheader();z.writerows(rows)
rows=[];trouble=[]
expected={'junkOrder':'instanced','classC':'Blender','springSafe':'WindowServer','perfumeRaw':'WindowServer','raceC':'WindowServer',
          'scanRefTiles':None,'scanNeo':'instanced','phoneScenes':'Blender'}
for row in csv.DictReader((r/'incidents.csv').open()):
    name=row['label'];frame=r/'evidence'/name
    cold,pre=[load(r/f'{s}-{name}.json') for s in ('arrival','before')]
    active=load(frame/'idle.json')
    assert pre['at']-cold['at']>=4 and pre['at']<float(row['start'])+1
    assert int(row['pre'])==pre['gpu']['Device']<16
    assert len(active['device'])==5 and active['median']==statistics.median(active['device'])
    assert active['ok'] and active['median']<=12 and max(active['device'])<25 and sum(i>=16 for i in active['device'])<2
    assert 0<active['window_median']<=60
    proof=dict(label=name,owner=row['ticket'],cold=cold['gpu']['Device'],gap=round(pre['at']-cold['at'],3),pre=pre['gpu']['Device'],
        idle='/'.join(map(str,active['device'])),ws_cpu=active['window_median'],rc=row['rc'])
    rows.append(proof)
    if name not in expected:continue
    assert int(row['rc'])!=0
    f=r/(name+'-recovery.log')
    log=f.read_text()
    events=[]
    for line in log.splitlines():
        cause=re.search(r' (WindowServer|instanced|Blender)\[(\d+):.*?(kIOGPUCommandBufferCallbackError\w+)',line)
        if not cause:continue
        app,pid,reason=cause.groups()
        t=datetime.datetime.strptime(line[:23],'%Y-%m-%d %H:%M:%S.%f').replace(tzinfo=ZoneInfo('America/Los_Angeles')).timestamp()
        if int(row['start'])<=t<=int(row['end'])+1:events.append((app,pid,reason,line[:23]))
    assert events
    implicated=[v for v in events if not v[2].endswith('InnocentVictim')]
    assert set(v[0] for v in implicated)==({expected[name]} if expected[name] else set())
    head=implicated[0] if implicated else ('unknown','','victims only',events[0][3])
    trouble.append(dict(label=name,ticket=row['ticket'],local_time=head[3],process=head[0],pid=head[1],reason=head[2],
        victims=len(events)-len(implicated),sha=sha(f)))
csvwrite(r/'idle-ledger.csv',rows)
csvwrite(r/'recovery.csv',trouble)
print(len(rows),'leases',len(trouble),'device exclusions',sum(a['cold']>=16 for a in rows),'cold reads >=16')
assert len(trouble)==len(expected)

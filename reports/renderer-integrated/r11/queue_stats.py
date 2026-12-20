"""Read only our own start/release receipts. No synchronous queue operations."""
import re,csv,json,statistics,datetime
from pathlib import Path
o=Path(__file__).resolve().parent
stamp=datetime.datetime.strptime((o/"round-open.txt").read_text().strip(),"%H:%M:%S PST %Y-%m-%d").strftime("%Y-%m-%d %H:%M:%S")
lines=[s for s in (o.parents[2]/'.gpu-queue/log.txt').read_text().splitlines()
       if s[:19]>=stamp and re.search(r'\s(?:take|free)\s+nb-integrated-r4\s+pid ',s)]
(o/'fifo.log').write_text(''.join(l+'\n' for l in lines))
events={}
for line in lines:
    typ,_,_,pid=line.split()[2:6]
    m=re.search(r'(?:等了|拿了)\s+(?:(\d+)m)?(\d+)s(?:\s|$)',line)
    assert m,line
    d=int(m[1] or 0)*60+int(m[2])
    if typ=='take':
        assert pid not in events
        events[pid]=dict(pid=pid,batch=line.split()[-1] if 'start11.sh' in line else 'saved',start=line[:19],wait_s=d,end='',held_s=None)
    else:
        assert pid in events and d<570
        events[pid].update(end=line[:19],held_s=d)
with (o/'queue.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=next(iter(events.values())))
    w.writeheader()
    w.writerows(events.values())
for line in (o/'queue.log').read_text().splitlines():
    if ' PLAN ' in line:
        pid,old,_,actual,*_=line.split(' PLAN ')[1].split()
        if pid in events:events[pid]['batch']=actual
wait=[r['wait_s'] for r in events.values()]
held=[r['held_s'] for r in events.values() if r['held_s'] is not None]
aborted=sum(int(x) for x in re.findall(r'CANCEL \S+ (\d+) seconds', (o/'queue.log').read_text()))
summary=dict(takes=len(wait),releases=len(held),wait_s=sum(wait),held_s=sum(held),max_hold_s=max(held,default=0),median_wait_s=statistics.median(wait),cancelled_wait_s=aborted,total_wait_s=sum(wait)+aborted)
(o/'queue-stats.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)

"""Cross-check session, hardware leases and stale entries without inventing missing END, FREE or RETURN events."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,json,re,sys
r=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
g=read(r/'final/registry.json')
assert (r/'revision.txt').read_text().strip()==g['head']
local=ZoneInfo('America/Los_Angeles')
zone=ZoneInfo('Asia/Taipei')
def iso(t):return datetime.fromtimestamp(t,zone).isoformat() if t else ''
def clock(s):return int(datetime.strptime(s,'%Y-%m-%d %H:%M:%S').replace(tzinfo=local).timestamp())
fifo=(r.parents[2]/'.gpu-queue/log.txt').read_text().splitlines()
records=[];excerpt=[];waiting=[]
for folder,entry in [('audit','.integrate/rr15/start14.sh audit'),('final','.integrate/rr15/delivery_start13.sh '),('water-fresh','integrated/r15/water-ticket.sh inside'),('motion','integrated/r15/motion/start.sh inside'),('candidate','integrated/r15/candidate/start.sh inside'),('window','integrated/r15/window/start.sh inside'),('qa-crop','integrated/r15/qa-crop/start.sh inside'),('rendercheck','integrated/r15/rendercheck/start.sh inside'),('library','integrated/r15/library/start.sh inside')]:
    path=r if folder=='audit' else r/folder
    if not (path/'queue.log').exists():continue
    ledger={}
    for line in (path/'queue.log').read_text().splitlines():
        if folder=='audit':
            date,ev,label,*data=line.split(' 2026 ')[0],*line.split(' 2026 ')[1].split()
            stamp=int(datetime.strptime(date.split(' PST')[0]+' 2026','%a %b %d %H:%M:%S %Y').replace(tzinfo=local).timestamp())
        else:
            stamp,ev,label,*data=line.split()
            stamp=int(stamp)
        if folder=='final':assert label in g['suite'] or re.fullmatch('film(seq|ref)[1-9][0-9]*',label)
        else:assert label=={'audit':'audit','motion':'motion','water-fresh':'water','candidate':'candidate','window':'window','qa-crop':'qa-crop','rendercheck':'rendercheck','library':'library'}[folder]
        e=ledger.setdefault(label,{})
        assert g['start']<=stamp<=g['stop']+15 and ev not in e
        if ev=='TAKE':e['pid']=data[0]
        if ev=='END':assert e['pid']==data[0]
        if ev=='RETURN':e['rc']=int(data[0])
        e[ev]=stamp
    for k,e in ledger.items():
        pid=e.get('pid');seen={}
        for line in fifo:
            if not line.endswith(entry+(k if folder=='final' else '')):continue
            m=re.match(r'^(.{19})\s+(take|free|stale)\s+nb-integrated-r4\s+pid\s+(\d+)\s',line)
            if not m or m[3]!=pid:continue
            t=clock(m[1])
            if not g['start']<=t<=g['stop']+15:continue
            assert m[2] not in seen
            seen[m[2]]=t;excerpt.append(line)
        # The shared FIFO appends a note to stale lines. No substitute release timestamp.
        if 'RETURN' not in e:
            for line in fifo:
                if not pid or 'pid '+pid+' ' not in line or ' stale ' not in line or entry+k+' ' not in line:continue
                t=clock(line[:19])
                if not g['start']<=t<=g['stop']+15:continue
                assert 'stale' not in seen
                seen['stale']=t;excerpt.append(line)
            if 'stale' not in seen:
                waiting.append(k)
                continue
            assert seen.keys()=={'take','stale'} and not e.get('END')
            assert folder=='final' and k=='water' and pid=='31231'
        else:
            assert e['REQUEST']<=e['TAKE']<e['END']<=e['RETURN']
            assert seen.keys()=={'take','free'} and 0<=seen['free']-e['END']<=2,(folder,k,seen,e)
            assert seen['free']-seen['take']<570 and e['END']-e['TAKE']<570
        assert abs(seen['take']-e['TAKE'])<=2 and seen['take']>=e['REQUEST']-1
        good=e.get('rc')==0
        if folder!='audit':
            receipt=path/('lease-'+k+'.json')
            if good or receipt.is_file():
                v=read(receipt)
                assert v['owner']==pid and v['scene']==k and v['head']==g['head']
                if good:assert v['exclusive'] and 0<e['END']-e['TAKE']<=min(569,v['limit']+2)
        records.append(dict(folder=folder,key=k,pid=pid,purpose={'rendercheck':'preflight only','library':'isolated CPU fix library','qa-crop':'isolated CPU fix workspace','window':'isolated crop QA','candidate':'isolated patch QA','motion':'isolated motion QA','audit':'pre-freeze QA','final':'frozen suite','water-fresh':'fresh isolated capture'}[folder],requested=iso(e['REQUEST']),taken=iso(seen['take']),released=iso(seen.get('free')),stale_removed=iso(seen.get('stale')),returned=iso(e.get('RETURN')),status=e.get('rc','interrupted'),complete_clean=good,wait_s=e['TAKE']-e['REQUEST'],fifo_held_s=seen['free']-seen['take'] if 'free' in seen else None,head=g['head'] if folder!='audit' else (r/'base.txt').read_text().strip()))
records.sort(key=lambda item:item['taken'])
assert all(x['taken']>=(y['released'] or y['stale_removed']) for y,x in zip(records,records[1:]))
if '--complete' in sys.argv:
    assert not waiting
    assert set(g['suite']).issubset(x['key'] for x in records if x['folder']=='final')
    assert len(excerpt)==len(records)*2
with (r/'all-tickets.csv').open('w') as fp:
    w=csv.DictWriter(fp,fieldnames=records[0],lineterminator='\n')
    w.writeheader();w.writerows(records)
(r/'fifo-evidence.log').write_text('\n'.join(sorted(excerpt,key=lambda s:s[:19]))+'\n')
print('Tickets checked',len(records),'waiting',waiting,'incomplete or discarded',[(x['key'],x['pid']) for x in records if not x['complete_clean']])

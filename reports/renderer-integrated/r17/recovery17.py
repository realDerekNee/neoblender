"""Join unsuccessful FIFO attempts with the process named by the driver's event."""
from receipts17 import *
from datetime import datetime,timezone,timedelta
import zoneinfo
events=[
    ('fullMirror','animation','render-test',23460,'dual-slot animation',''),
    ('scan','scan','instanced',25133,'first film request','scan/post'),
    ('r1speaker','speaker','gpu_bench',36110,'32 / seed 2027 / trace command 2','r1speaker/batch/focus-192-2027'),
    ('speakerSerial','speaker-serial','gpu_bench',40587,'48 / seed 365 / trace command 390',read(r/'r1-faults.json')[1]['folder']),
    ('waterPair','water','gpu_bench',52211,'seed 7919 / ideal guide','waterPair/water/transmission/neo-7919'),
    ('movie1','film','WindowServer',671,'Cycles / frame 13 / Blender 56722 victim','reel/film/cycles-013'),
    ('abSpring','r1-spring','instanced',62725,'R1 / film 1','abSpring/repeat/post1'),
    ('lazyPhone','lazy','gpu_bench',90469,'specialization on / seed 2027 / trace 43 and 44, affected process only','lazyPhone/library/lazyOn-144-2027'),
    ('splitMonster','split','production',73664,'R1 / emitter off / trace command 10','splitMonster/switch/r1off1/trace')]
data=[]
for ticket,key,name,pid,detail,folder in events:
    path=r/(key+'-recovery.log')
    log=path.read_text()
    unknown = ticket=='lazyPhone'
    if unknown:
        assert not any(t in log for t in ('Caused GPU Hang','Interactivity'))
        assert any('WindowServer[671:' in s and 'victim of GPU' in s for s in log.splitlines())
    trigger=next(s for s in log.splitlines() if name+'['+str(pid)+':' in s and ('Caused GPU Hang' in s or 'Interactivity' in s or (unknown and 'victim of GPU' in s)))
    loc=datetime.fromisoformat(trigger[:23]).replace(tzinfo=zoneinfo.ZoneInfo('America/Los_Angeles'))
    t=q[ticket]
    assert t['rc'] and not t['owner'] in good
    assert t['TAKE']<=loc.timestamp()<=t['END']+1
    if name=='WindowServer':
        assert any('Blender[56722:' in s and 'victim' in s for s in log.splitlines())
    command=None
    short=[]
    if folder:
        command=read(r/folder/'request.json')
        assert command['owner']==t['owner']
        short=[a[:500] for a in (r/folder/'run.log').read_text().splitlines()
               if any(k in a for k in ('DISCARD','Interactivity','GPU Hang','kIOGPU','GPU error/recovery','trace command','expected \'FILM'))][:6]
        assert short
    data.append(dict(label=ticket,owner=t['owner'],process=name,pid=pid,taipei=loc.astimezone(timezone(timedelta(hours=8))).isoformat(),
        detail=detail,kind='victim-only' if unknown else 'hang' if 'Caused GPU Hang' in trigger else 'interactivity',system=trigger,source_sha=sha(path),
        request=command,output=short,eligible=False))
data.sort(key=lambda record: record['taipei'])
write(data,r/'recovery-index.json')
print(len(data),'excluded events inside the recorded lease',sum(e['kind']=='hang' for e in data),'hangs')

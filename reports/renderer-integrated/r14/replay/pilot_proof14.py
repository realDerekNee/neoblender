"""Reject stale, failed or contended pilot tickets. There is no read path from here to the final table."""
from pathlib import Path
import json,csv,sys,statistics,datetime,math
sys.path.insert(0,str(Path(__file__).resolve().parent/'rc14'))
import lane13 as l
import proof13 as p
import extra_proof13 as ex
import delivery13 as run
from delivery_report13 import physical
import frozen13
import equal_noise as e
z=run.MARK
assert l.o==z and not sys.flags.optimize
run.verify()
l.head=(z/'pilot-revision.txt').read_text().strip()
frozen13.git('diff','--quiet',l.head,frozen13.FROZEN,'--','crates','bench','Cargo.lock','Cargo.toml')
assert len(l.head)==40 and not frozen13.git('show','-s','--format=%s',l.head).startswith('FREEZE ')
safety=physical()
log=(z/'queue.log').read_text().splitlines()
by={}
for s in log:
    day,month,num,clock,zone,year,ev,key,*tail=s.split()
    assert zone=='PST'
    dt=datetime.datetime.strptime(f'{year} {month} {num} {clock}','%Y %b %d %H:%M:%S')
    q=by.setdefault(key,dict(ticket=key,owner=None,status=None,wait_s=None,hold_s=None))
    assert ev not in q
    q[ev]=dt.isoformat()
    if ev=='TAKE':q['owner']=tail[0]
    if ev=='END':assert q['owner']==tail[0]
    if ev=='RETURN':q['status']=int(tail[0])
for q in by.values():
    def duration(start,stop):
        return int((datetime.datetime.fromisoformat(q[stop])-datetime.datetime.fromisoformat(q[start])).total_seconds())
    if 'TAKE' in q:q['wait_s']=duration('REQUEST','TAKE')
    if 'END' in q:
        q['hold_s']=duration('TAKE','END')
        assert 0<q['hold_s']<570
l.write(by,z/'tickets.json')
passers={}
summary=[]
for key in e.SUITE:
    row=dict(scene=key,head=l.head,ticket=None,cycles_ms=None,neo_ms=None,noise_cycles=None,noise_neo=None,ratio=None,decision='未预跑',note=None)
    summary.append(row)
    label='phone_metal' if key=='phone_dark' and 'phone_metal' in by else key
    if key=='phone_dark' and 'phone_144' in by:label='phone_144'
    if key=='speaker_light' and 'speaker_pixels' in by:label='speaker_pixels'
    if key=='monster' and 'monster_graph' in by:label='monster_graph'
    if label not in by:continue
    q=by[label]
    row.update(ticket=q['owner'],decision='等待结束')
    if q['status'] is None:continue
    if q['status']!=0:
        row['decision']='弃票 '+str(q['status']);continue
    t=p.lease(label)
    assert t and t['owner']==q['owner'] and t['exclusive'] and t['head']==l.head
    row['decision']='未完成共同参考'
    if key in run.RENDERERS:
        result=p.still(key,label,t)
        if key=='perfume_glass':
            row['decision']='无 200% 人工通过记录';continue
    elif key in ['monster','classroom','junk','spring']:
        records,seeds=ex.large(key,t,p.verify_job)
        if not records:continue
        result=p.one(key,label,records,seeds)
    else:raise ValueError('pilot not registered')
    trial=z/(label+'-trials.csv')
    if not trial.exists():continue
    rows=list(csv.DictReader(trial.open()))
    cy,=[r for r in rows if r['tag']=='cycles']
    row.update(cycles_ms=cy['ms'],noise_cycles=cy['noise_pct'],note=trial.name,decision='未过全部门槛')
    neo=[r for r in rows if r['tag']!='cycles']
    if len(neo)==1:
        row.update(neo_ms=neo[0]['ms'],noise_neo=neo[0]['noise_pct'])
    if not result:continue
    assert result['owner']==q['owner'] and result['head']==l.head
    row.update(neo_ms=result['neo_ms'],noise_neo=result['neo_noise'])
    if not safety:row['decision']='物理门不全';continue
    passers[key]=result
    row.update(decision='预跑通过',ratio=result['cycles_ms']/result['neo_ms'])
l.write(passers,z/'pilot-pairs.json')
p.dump('summary.csv',summary)
print('physical',safety,'preflight only',[(q['scene'],q['decision'],q['ratio']) for q in summary if q['ticket']])

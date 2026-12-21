"""Read completed leases and system diagnostics. Stop before another dispatch on two consecutive device failures."""
import re,sys,subprocess as sp,datetime as dt,json,time
from pathlib import Path
d=Path(__file__).resolve().parent
items={}
for row in (d/'queue.log').read_text().splitlines():
    words=row.split()
    at,action,label=words[:3]
    item=items.setdefault(label,{})
    item[action]=int(at)
    if action=='TAKE':item['pid']=int(words[3])
    if action=='RETURN':item['rc']=int(words[3])
streak=0
def wall(t):return dt.datetime.fromtimestamp(t).strftime('%Y-%m-%d %H:%M:%S')
haz=re.compile(r'kIOGPU|InnocentVictim|ImpactingInteractivity|GPU Hang|MTLCommandBufferError|Metal command buffer error|GPU error/recovery',re.I)
for label,t in items.items():
    assert 'RETURN' in t,(label,'existing ticket')
    if 'TAKE' not in t:continue
    stamp=d/(label+'-safety.json')
    if not stamp.exists():
        assert 'END' in t
        pred='process != "log" AND (eventMessage CONTAINS "kIOGPU" OR eventMessage CONTAINS "GPU error/recovery" OR eventMessage CONTAINS "ImpactingInteractivity" OR eventMessage CONTAINS "GPU Hang")'
        cmd=['/usr/bin/log','show','--style','compact','--start',wall(t['TAKE']),'--end',wall(t['END']+1),'--predicate',pred]
        log=sp.check_output(cmd,text=True)
        lines=[ln for ln in log.splitlines() if haz.search(ln)]
        if lines:(d/(label+'-recovery.log')).write_text('\n'.join(lines)+'\n')
        files=[d/f'job-{label}.log',*(d/'evidence'/label).rglob('*.log')]
        seen=[str(f.relative_to(d)) for f in files if f.exists() and haz.search(f.read_text(errors='ignore'))]
        proof=dict(t,local=wall(t['TAKE']),lease=label,device=bool(seen or lines or t['rc']==76),logs=seen,errors=len(lines))
        stamp.write_text(json.dumps(proof,indent=2)+'\n')
        print(proof)
    data=json.loads(stamp.read_text())
    assert data['pid']==t['pid'] and data['rc']==t['rc']
    if data['device']:streak+=1
    elif not t['rc'] and label not in ('cpuC','poseOnly','qaHost'):streak=0
    if streak>=2:raise SystemExit('two device incidents. Stop all GPU work.')
print('device streak',streak)

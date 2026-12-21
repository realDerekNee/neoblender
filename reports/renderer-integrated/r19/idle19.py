"""Record OS graphics load without changing any process. Gate on the quiescent lock sample."""
from pathlib import Path
import time,datetime,os,json,re,subprocess as sp,statistics as stats,shutil
def draw():
    raw=sp.check_output(['/usr/sbin/ioreg','-r','-c','IOAccelerator','-l','-w0'],text=True)
    data={k:int(v) for k,v in re.findall(r'"(Device|Renderer|Tiler) Utilization %"=(\d+)',raw)}
    assert 0<=data['Device']<=100
    procs=[]
    for line in sp.check_output(['ps','-axww','-o','pid=,ppid=,%cpu=,command='],text=True).splitlines():
        fields=line.strip().split(None,3)
        if len(fields)!=4:continue
        pid,parent,cpu,cmd=fields
        if cmd.startswith('/System/') and '/WindowServer' in cmd.split(' ',1)[0]:name='WindowServer'
        elif '--type=gpu-process' in cmd and ('/Arc.app/' in cmd or 'Arc Helper' in cmd) and cmd.startswith('/'):name='Arc GPU'
        elif cmd.startswith('/Applications/Blender.app/Contents/MacOS/Blender'):name='Blender'
        else:continue
        procs.append(dict(pid=int(pid),ppid=int(parent),cpu=float(cpu),name=name))
    return dict(at=time.time(),gpu=data,process=procs)
def inspect(folder,n=5):
    assert shutil.disk_usage(folder).free>6*2**30
    samples=[]
    for i in range(n):
        if i:time.sleep(.83)
        samples.append(draw())
    load=[x['gpu']['Device'] for x in samples]
    worker=[sum(t['cpu'] for t in x['process'] if t['name']=='WindowServer') for x in samples]
    ok=stats.median(load)<=12 and max(load)<25 and sum(k>=16 for k in load)<2 and min(worker)>0 and stats.median(worker)<=60
    record=dict(ok=ok,median=stats.median(load),window_median=stats.median(worker),device=load,samples=samples)
    (folder/'idle.json').write_text(json.dumps(record,indent=2)+'\n')
    print('IDLE',ok,load,worker,flush=True)
    return ok
if __name__=='__main__':
    import sys
    s=draw()
    s['queued']=Path('../../.gpu-bench.lock').exists()
    print(json.dumps(s))
    if not s['queued'] and (s['gpu']['Device']>=16 or sum(x['cpu'] for x in s['process'] if x['name']=='WindowServer')>60):
        sys.exit(75)

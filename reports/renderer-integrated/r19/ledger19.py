"""Independent queue and system validation after scratch buffers have been released."""
from pathlib import Path
import json,csv,statistics as stats,hashlib,math,sys,shutil
r=Path(__file__).resolve().parent
def load(f):return json.loads(f.read_text())
events=list(csv.DictReader((r/'incidents.csv').open()))
seen=set()
end=0
rows=[]
for e in events:
    d=r/'evidence'/e['label']
    assert int(e['request'])>=end and int(e['wait_s'])>=0 and 0<=int(e['held_s'])<=570
    assert int(e['end'])-int(e['start'])==int(e['held_s'])
    end=int(e['end'])
    assert e['ticket'] not in seen
    seen.add(e['ticket'])
    if not (d/'manifest.json').exists():
        assert e['label']=='probe73' and int(e['rc'])!=0
        continue
    if (d/'idle.json').exists():
        a=load(d/'idle.json')
        z=a['samples']
        assert len(z)==5 and min(x['at'] for x in z)>=int(e['start']) and max(x['at'] for x in z)<end+1
        assert a['device']==[x['gpu']['Device'] for x in z]
        cpu=lambda process:stats.median(sum(u['cpu'] for u in x['process'] if u['name']==process) for x in z)
        pid=lambda process:'/'.join(map(str,sorted({u['pid'] for x in z for u in x['process'] if u['name']==process})))
        assert cpu('WindowServer')==a['window_median']
        vals=a['device']
        assert a['ok']==(stats.median(vals)<=12 and max(vals)<25 and sum(k>=16 for k in vals)<2 and 0<cpu('WindowServer')<=60)
        rows.append(dict(label=e['label'],owner=e['ticket'],pre=e['pre'],device='/'.join(map(str,vals)),median=stats.median(vals),
          window_server_pid=pid('WindowServer'),window_cpu=cpu('WindowServer'),arc_pid=pid('Arc GPU'),arc_cpu=cpu('Arc GPU'),blender_pid=pid('Blender'),blender_cpu=cpu('Blender'),accepted=a['ok'],rc=e['rc']))
    if int(e['rc']):continue
    if (d/'continuous.json').is_file():
        z=load(d/'continuous.json')
        assert not z['errors'] and z['samples']
    for f in d.rglob('run.log'):
        z=f.read_text(errors='replace')
        assert not any(v in z for v in ('DISCARD ','GPU Hang','kIOGPU','MTLCommandBufferError','CPU fallback','Metal retry')),f
        if e['label']=='cpuC':
            assert all(t.get('device') in (None,'cpu') for t in map(json.loads,f.with_name('data.jsonl').read_text().splitlines()))
            continue
        assert ' lock '+e['ticket']+' ' in z and ' end '+e['ticket']+' 0' in z,f
with (r/'idle.csv').open('w') as fp:
    c=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
    c.writeheader();c.writerows(rows)
print('leases',len(events),'pre-entry denials',[f.stem for f in r.glob('before-*.json') if f.stem[7:] not in {e['label'] for e in events}])
print('idle medians',min(a['median'] for a in rows),max(a['median'] for a in rows),'ws',min(a['window_cpu'] for a in rows),max(a['window_cpu'] for a in rows))

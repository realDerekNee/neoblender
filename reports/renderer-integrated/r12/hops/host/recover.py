"""Preserve the first run and only recover host trace metrics in a separate namespace."""
from pathlib import Path
import sys,json,subprocess as sp
p=Path(__file__).resolve().parent
raw=(p/'monster.log').read_text().splitlines()
z=json.loads((p/'monster-order.json').read_text())
cuts=[999]+sum(z['orders'],[])+[999]
gpu=[l.split()[1:] for l in raw if l.startswith('HOPS_FUSED ')]
row,=[json.loads(l[7:]) for l in raw if l.startswith('RESULT ')]
assert not any('DISCARD' in l or 'GPU Hang' in l or 'CPU fallback' in l or 'Metal retry' in l for l in raw)
assert len(cuts)==len(row['trace_ms']) and [int(t[0]) for t in gpu]==cuts
assert all(float(v)==0 and int(n)==0 for c,v,n in gpu) and row['device']=='metal' and min(row['trace_ms'])>0
assert json.loads(json.loads((p/'monster-job.json').read_text())['command'][-1])['spp']==z['spp'] and row['seeds']==[42]*len(cuts)
z.update(records=[[c,t,None] for c,t in zip(cuts,row['trace_ms'])],source='RESULT.trace_ms (host, no GPU buffers retained)',scored=False)
(p/'monster-raw.json').write_text(json.dumps(z,indent=2))
script=p.parent/'score.py'
exec(compile(script.read_text(),str(script),'exec'),{'__file__':str(p/'score.py')})

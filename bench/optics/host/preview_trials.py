#!/usr/bin/env python3
"""Time two WebAssembly modules and check equal unfiltered RGBA data."""
from pathlib import Path
from load_check import admission,observe,busy
from measure import write,digest
from summarize_trials import stats,samples as observe_stats
import subprocess,sys,json,argparse
base=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('old',type=Path)
p.add_argument('new',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--repeats',type=int,default=6)
p.add_argument('--resume',action='store_true')
p.add_argument('--quick',action='store_true')
p.add_argument('--scene',default=base.parent/'scenes'/'relay-motion.nb',type=Path)
p.add_argument('--full',action='store_true')
a=p.parse_args()
scene=a.scene
bins={'before':a.old,'after':a.new}
cases={320:4,480:8} if not a.quick else {128:4}
if a.full and not a.quick:cases[960]=16
result=dict(node=subprocess.check_output(['node','--version'],text=True).strip(),source=digest(scene),
            hashes={k:digest(b/'pkg/neoblender_wasm_bg.wasm') for k,b in bins.items()},
            repeats=a.repeats,bounces=5,seed=120,cases={})
if a.resume and a.output.exists():
    prev=json.loads(a.output.read_bytes())
    assert all(prev[k]==v for k,v in result.items() if k!='cases')
    result=prev
for i in range(a.repeats):
    for j,(w,n) in enumerate(cases.items()):
        frame=30+(i//2)%2
        row=result['cases'].setdefault(str(w),dict(spp=n,runs=[],load=[],overlap=[],images={}))
        if len(row['runs'])>i:continue
        pair={};load={}
        for name in list(bins)[::1 if (i+j)%2==0 else -1]:
            while True:
                v=load[name]=[]
                admission(v)
                raw=subprocess.check_output(['node',base/'preview_times.mjs',bins[name],scene,str(w),str(n),str(frame)])
                if v:v.append(observe())
                z=json.loads(raw)
                assert z.pop('version')==result['node']
                assert z.pop('wasm')==result['hashes'][name]
                for key in ('raw','first','filtered'):
                    tag=str(frame)+'-'+key+('-'+name if key=='filtered' else '')
                    checksum=z.pop(key)
                    assert row['images'].setdefault(tag,checksum)==checksum
                if not busy(v):break
                row['overlap'].append(dict(load=v,name=name,timing=z))
            pair[name]=dict(frame=frame,**z)
        row['runs'].append(pair)
        if any(load.values()): row['load'].append(load)
        row['timing']={k:stats(*[[r[b][k] for r in row['runs']] for b in bins]) for k in ('first_ms','preview_ms','trace_ms','display_ms','resolve_ms')}
        row['observations']=observe_stats(row)
        print(w,n,i+1,[(k,round(row['timing'][k]['paired_pct_saved'],2)) for k in ('first_ms','preview_ms','resolve_ms')],flush=True)
        write(a.output,result)

#!/usr/bin/env python3
"""Balanced same-host comparison of unmodified npm builds, one process per measurement."""
import json,subprocess,sys,itertools,statistics as stats,hashlib,argparse,time
from pathlib import Path

here=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('pre',type=Path,help='45e6d39d npm/')
p.add_argument('old',type=Path,help='ad525418 npm/')
p.add_argument('new',type=Path,help='candidate npm/')
p.add_argument('source',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--quick',action='store_true')
p.add_argument('--only',choices=('960','small'))
a=p.parse_args()
assert not sys.flags.optimize
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
bins={k:getattr(a,k) for k in ('pre','old','new')}
node=subprocess.check_output(['node','--version'],text=True).strip()
result=dict(node=node,hashes={k:sha(b/'pkg/neoblender_wasm_bg.wasm') for k,b in bins.items()},
            bounces=5,seed=120,cases={})
# Mirror the order within each pair of rounds. Each build occupies
# every position the same number of times. Keep the two frames in each pair identical.
orders=[('pre','old','new'),('new','old','pre'),('old','pre','new'),('new','pre','old'),
        ('old','new','pre'),('pre','new','old')]
scenes=[('relay',960,16),('relay',480,8),('relay',320,4),('zephyr',480,8),('amber',480,8)]
if a.only:scenes=[e for e in scenes if (e[1]==960)==(a.only=='960')]
if a.quick:scenes=[('relay',128,4)];orders=orders[:2]
for j,(name,w,n) in enumerate(scenes):
    scene=a.source/(name+'-motion.nb')
    label=name+'-'+str(w)
    case=result['cases'][label]=dict(spp=n,w=w,source=sha(scene),images={},runs=[],timing={})
    for i,order in enumerate(orders):
        frame=(30 if name=='relay' else 20)+(i//2)%2
        row={}
        for build in order:
            raw=subprocess.check_output(['node',here/'preview_times.mjs',bins[build],scene,str(w),str(n),str(frame)])
            z=json.loads(raw)
            assert z.pop('version')==node and z.pop('wasm')==result['hashes'][build]
            for key in ('first','raw','filtered'):
                tag=str(frame)+'-'+key+('-'+build if key=='filtered' else '')
                checksum=z.pop(key)
                assert case['images'].setdefault(tag,checksum)==checksum,(label,tag)
            row[build]=dict(frame=frame,**z)
        case['runs'].append(row)
        for field in ('first_ms','preview_ms','trace_ms','display_ms','resolve_ms'):
            obs={k:[v[k][field] for v in case['runs']] for k in bins}
            med={k:stats.median(v) for k,v in obs.items()}
            def delta(k):
                pc=[100*(1-y/x) for x,y in zip(obs[k],obs['new'])]
                return dict(paired_pct=stats.median(pc),win=sum(x>0 for x in pc),n=len(pc),
                        median_diff_ms=med[k]-med['new'],pct=100*(1-med['new']/med[k]),
                        min_pct=min(pc),max_pct=max(pc))
            case['timing'][field]=dict(medians=med,vs_pre=delta('pre'),vs_old=delta('old'))
        a.output.write_text(json.dumps(result,indent=1,allow_nan=False))
        print(label,frame,i+1,[(k,round(v['resolve_ms'],1)) for k,v in row.items()],flush=True)

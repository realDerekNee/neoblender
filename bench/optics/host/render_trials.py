#!/usr/bin/env python3
"""Serial full-frame tests. Record every trial and assert entire PNG file equality for BVH changes."""
from pathlib import Path
import argparse, statistics, itertools, json
from load_check import admission, observe, busy
from measure import cpu_env,digest,invoke,write

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('scratch',type=Path)
p.add_argument('program',type=Path,nargs='+')
p.add_argument('--suite',choices=['optics','walk','guided'],default='walk')
p.add_argument('--cases',default='relay,amber,zephyr,interior,garden')
p.add_argument('--spp',default='4',help='comma-separated sample budgets')
p.add_argument('--repeats',type=int,default=4)
p.add_argument('--threads',type=int,default=4)
p.add_argument('--scenes',type=Path,default=Path(__file__).resolve().parents[1]/'scenes')
p.add_argument('--tag',default='render')
p.add_argument('--resume',action='store_true')
p.add_argument('--keep',action='store_true')
a=p.parse_args()
assert not __import__('sys').flags.optimize
assert min(a.repeats,a.threads)>0
out=a.scratch.resolve()
out.mkdir(parents=True,exist_ok=True)
binlist=[f.resolve() for f in a.program]
names=[f.parent.name for f in binlist]
assert len(set(names))==len(binlist)
progs=dict(zip(names,binlist))
env=cpu_env(out,a.threads)
env['NB_DENOISER']='guided'
env.pop('NB_VIDEO_RGB',None)
optics=a.suite=='optics'
if optics: env.pop('NB_ADAPTIVE',None)
w,h=(960,600) if optics else (1920,1200)
scenes=['relay-motion'] if optics else a.cases.split(',')
entries=list(itertools.product(scenes,map(int,a.spp.split(','))))
data=dict(suite=a.suite,width=w,height=h,seed=120,threads=a.threads,repeats=a.repeats,
         adaptive='default' if optics else 'off',denoiser='none' if a.suite=='walk' else 'guided',
         binaries={k:digest(b) for k,b in progs.items()},inputs={k:digest(a.scenes/(k+'.nb')) for k in scenes},
         cases={})
path_report=out/(a.tag+'.json')
if a.resume and path_report.exists():
    prior=json.loads(path_report.read_bytes())
    assert all(prior[k]==v for k,v in data.items() if k!='cases')
    data=prior
for run in range(a.repeats):
    for j,(k,spp) in enumerate(entries):
        label=f'{k}-{spp}'
        frame=30+((run//2)%2) if optics else 0
        rr=data['cases'].setdefault(label,dict(scene=k,spp=spp,runs=[],png_sha256={}))
        if len(rr['runs'])>run:continue
        order=names[(run+j)%len(names):]+names[:(run+j)%len(names)]
        if len(names)==2:order=names if (run+j)%2==0 else names[::-1]
        pair={}
        checks={}
        for name in order:
            checks[name]=[]
            path=out/(f'{name}-{k}-{spp}-{frame}.png' if a.keep else 'sample.png')
            arg=[progs[name],'eval',a.scenes/(k+'.nb'),'--device','cpu','-W',str(w),'-H',str(h),'-s',str(spp),
                '--seed','120','--look','agx-punchy','--exposure','.35','--frame',str(frame)]
            if a.suite=='walk':arg+=['--no-denoise']
            while True:
                admission(checks[name])
                obj,stats=invoke(arg+['--pathtrace',path,'--json'],env,out)
                if checks[name]: checks[name].append(observe())
                info=obj['artifacts'][0]['details']
                assert (info['device'],info['width'],info['height'],info['seed'],info['requested_spp'])==('cpu',w,h,120,spp),info
                if a.suite!='walk': assert info['denoiser']=='guided',info
                sha=digest(path)
                assert sha==rr['png_sha256'].setdefault(str(frame)+('/'+name if optics else ''),sha),(name,label,frame,sha,rr['png_sha256'])
                pair[name]=dict(frame=frame,**{i:round(v,3) for i,v in stats.items()},
                                **{i:round(info[i],3) for i in ('trace_ms','denoise_ms','ms')})
                if not busy(checks[name]):break
                rr.setdefault('overlap',[]).append(dict(name=name,load=checks[name],timing=pair[name]))
                print('Overlap, repeating',label,name,flush=True)
                checks[name]=[]
        rr['runs'].append(pair)
        if any(checks.values()): rr.setdefault('load',[]).append(checks)
        rr['median']={name:{i:round(statistics.median(row[name][i] for row in rr['runs']),3)
                       for i in pair[name] if i!='frame'} for name in names}
        rr['paired_speedup']={name:{i:round(statistics.median(row[names[0]][i]/row[name][i] for row in rr['runs']),6)
                            for i in ('wall_ms','ms','trace_ms')} for name in names[1:]}
        print(label,run+1,[round(pair[n]['trace_ms']) for n in names],'speedup',
              [round(x['trace_ms'],3) for x in rr['paired_speedup'].values()],flush=True)
        write(out/(a.tag+'.json'),data)

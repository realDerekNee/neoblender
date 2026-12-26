#!/usr/bin/env python3
"""MCP edit round trips, same process for initial and warm renders.
Use: edit_latency.py old-cli new-cli scratch [--cases parent10000,auto10000,bvh206].
Each bvh case compares a SHA-256 of every actual PNG, including the first.
Other cases require the same complete MCP text after stripping EVAL_MS.
"""
import argparse,base64,hashlib,json,math,re,statistics,subprocess,sys,time
from pathlib import Path
from load_check import admission, observe, busy
from measure import cpu_env,digest,write
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('base',type=Path)
p.add_argument('candidate',type=Path)
p.add_argument('out',type=Path)
p.add_argument('--cases',default='root10000,parent4096,parent10000,auto10000,bvh144,bvh205,bvh206,bvh225,bvh324,bvh384')
p.add_argument('--pairs',type=int,default=2)
p.add_argument('--edits',type=int,default=5)
p.add_argument('--threads',type=int,default=1)
p.add_argument('--tag',default='latency')
p.add_argument('--resume',action='store_true')
p.add_argument('--legacy',type=Path,help='also benchmark the binary before the compact cache')
a=p.parse_args()
assert a.pairs>0 and a.edits>0 and not sys.flags.optimize
out=a.out.resolve()
out.mkdir(parents=True,exist_ok=True)
bins={'before':a.base.resolve(),'after':a.candidate.resolve()}
if a.legacy:bins['legacy']=a.legacy.resolve()
import itertools
orders=list(itertools.permutations(bins))
if a.legacy:orders=[orders[i] for i in (0,5,3,1,4,2)]
env=cpu_env(out,a.threads)
env['NB_DEBUG']='1'
env.pop('NB_ADAPTIVE',None)
def median(values):return round(statistics.median(values),3)
def scene(k,n):
    side=math.ceil(n**.5)
    intro='timeline(fps=24,frames=120)\n'
    if k in ('bvh','long','short'):
        cuts=48 if k=='bvh' else 128
        spacing=2.4
        lens=dict(bvh=45,long=400,short=22)[k]
        pos=','.join('(%g,%g,1)'%((i%side-side*.5)*spacing,(i//side-side*.5)*spacing) for i in range(n))
        return (intro+f'_s=sphere(1,{cuts},{cuts//2}) | mat("gold")\ninst(_s,at=[{pos}],prefix="orb")\n'
          f'light_area("key",pos=(1,-3,10),energy=300)\ncam("hero",pos=(4,-{2*spacing*side},{spacing*side}),target=(0,0,1),lens={lens})\n'
          f'anim_cam("hero",0..120,lens=({lens},{lens+5}),ease="linear")')
    pos=','.join('(%g,%g,1)'%((i%side)*2,(i//side)*2) for i in range(n))
    camera='' if k=='auto' else 'cam("hero",pos=(5,-4,3),target=(0,0,0))\n'
    root='root=cube(.1) | move(0,0,.05)\n'
    assert k in ('root','parent','auto')
    parent='' if k=='root' else ' | parent(root)'
    return (intro+f'inst(cube(1),at=[{pos}],prefix="item")\n{root}{camera}mover=cube(1){parent}\n'
         'anim(mover,0..120,move=(0,0,2),ease="linear")\n'+'\n'.join(f'expect("size",mover,x=1,frame={i})' for i in range(120)))
def run(exe,k,src):
    debug=out/(a.tag+'.log')
    elapsed=[]
    checks=[]
    with debug.open('w') as log:
        proc=subprocess.Popen([exe,'mcp'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,env=env,cwd=out,text=True)
        def call(name,**args):
            msg=dict(jsonrpc="2.0",id=1,method="tools/call",params=dict(name="nb_"+name,arguments=args))
            payload=json.dumps(msg)+'\n'
            t=time.perf_counter_ns()
            proc.stdin.write(payload)
            proc.stdin.flush()
            answer=proc.stdout.readline()
            ms=(time.perf_counter_ns()-t)/1e6
            assert answer,debug
            reply=json.loads(answer)
            assert 'result' in reply and not reply['result'].get('isError'),str(reply)[:400]
            return round(ms,3),reply['result']['content']
        try:
            ms,init=call('eval',code=src,reset=True,lint=False)
            for i in range(a.edits+1):
                t,r=call('eval',code=f'light_area("key",pos=(1,-3,10),energy={300+i})',lint=k in ('long','short'),frame=10+i)
                content=r[0]['text']
                if k=='bvh':
                    t,r=call('render',mode="pathtrace",width=64,height=64,frame=i,samples=1,seed=73,denoise=False,device="cpu")
                    data=next(e['data'] for e in r if e['type']=='image')
                    payload=base64.b64decode(data)
                    assert payload.startswith(b'\x89PNG')
                else:
                    if k in ('root','parent','auto'):assert 'EXPECT: all 120 passed' in content,content[-100:]
                    payload=re.sub(r'EVAL_MS: \S+','',content).encode()
                elapsed.append(t)
                checks.append(hashlib.sha256(payload).hexdigest())
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)
            assert proc.returncode==0
    txt=debug.read_text()
    bvhtimes=[float(v) for v in re.findall(r'hb: bvh\s+([0-9.]+) ms',txt)]
    return dict(init_ms=ms,first_ms=elapsed[0],warm_ms=elapsed[1:],median_ms=median(elapsed[1:]),
                bvh_ms=bvhtimes,layout_hits=txt.count('reused CPU BVH layout'),wide_hits=txt.count('reused CPU BVH4')),checks
report=dict(binary_sha256={k:digest(v) for k,v in bins.items()},pairs=a.pairs,edits=a.edits,threads=a.threads,cases={})
path_report=out/(a.tag+'.json')
if a.resume and path_report.exists():
    prior=json.loads(path_report.read_bytes())
    assert all(prior[k]==v for k,v in report.items() if k!='cases')
    report=prior
for case in a.cases.split(','):
    k,num=re.fullmatch(r'([a-z]+)(\d+)',case).groups()
    src=scene(k,int(num))
    rr=report['cases'].setdefault(case,dict(pairs=[],source_sha256=hashlib.sha256(src.encode()).hexdigest()))
    assert rr['source_sha256']==hashlib.sha256(src.encode()).hexdigest()
    for i in range(len(rr['pairs']),a.pairs):
        pair={}
        load={}
        for name in orders[i%len(orders)]:
            load[name]=[]
            while True:
                admission(load[name])
                info,checks=run(bins[name],k,src)
                if load[name]:load[name].append(observe())
                assert checks==rr.setdefault('output_sha256',checks), (case,name,checks,rr['output_sha256'])
                pair[name]=info
                if not busy(load[name]):break
                rr.setdefault('overlap',[]).append(dict(name=name,load=load[name],timing=pair[name]))
                print('Overlap, repeating',case,name,flush=True)
                load[name]=[]
        rr['pairs'].append(pair)
        if any(load.values()):rr.setdefault('load',[]).append(load)
        write(out/(a.tag+'.json'),report)
        print(case,i+1,'first',[(name,round(values['first_ms'])) for name,values in pair.items()],flush=True)
    rr['first_ms']={name:median([pair[name]['first_ms'] for pair in rr['pairs']]) for name in bins}
    rr['paired_delta_ms']={name:median([pair[name]['first_ms']-pair['after']['first_ms'] for pair in rr['pairs']]) for name in bins if name!='after'}
    stats=rr['ms']={name:median([v for pair in rr['pairs'] for v in pair[name]['warm_ms']]) for name in bins}
    hits=rr['layout_hits']={name:sum(pair[name]['layout_hits'] for pair in rr['pairs']) for name in bins}
    print(case,stats,'layout hits',hits,'match',flush=True)
    write(out/(a.tag+'.json'),report)

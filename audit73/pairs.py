"""Run unmodified release binaries on the same worker. No persistent daemon."""
from pathlib import Path
import json, time, statistics, subprocess, os, hashlib
out=Path('../results').resolve()
clis={'before':Path('../before-src/target/release/neoblender').resolve(),
      'after':Path('../target/release/neoblender').resolve()}
cases={
    'contact':('contact.nb',320,200,4),
    'mask':('mask.nb',320,200,32),
    'hdr':('hdr.nb',320,200,16),
    'product':('../examples/02_studio_product_turntable.nb',480,300,16),
}
summary={}
for name,(src,w,h,samples) in cases.items():
    args=['--view','iso','--studio-samples',str(samples)] if name=='contact' else ['--device','cpu','--seed','1','-s',str(samples)]
    if name=='hdr': args+=['--no-denoise']
    data={k:[] for k in clis}
    summary[name]=dict(args=args,src=src,width=w,height=h,observations=data)
    for i in range(9):
        for engine in (list(clis) if i%2 else list(reversed(clis))):
            target=out/(name+'-'+engine+'.png')
            cmd=[str(clis[engine]),'eval',src,'--render' if name=='contact' else '--pathtrace',str(target),'-W',str(w),'-H',str(h),*args,'--json']
            env=dict(os.environ,NB_CACHE_DIR=str(out.parent/('cache-'+engine)))
            start=time.perf_counter()
            result=subprocess.run(cmd,text=True,capture_output=True,timeout=100,env=env)
            elapsed=(time.perf_counter()-start)*1000
            if result.returncode:
                raise RuntimeError([cmd,result.stdout[-800:],result.stderr[-800:]])
            meta=json.loads(result.stdout)['artifacts'][0]['details']
            if name!='contact': assert meta['device']=='cpu',meta
            sha=hashlib.sha256(target.read_bytes()).hexdigest()
            if i: data[engine].append(dict(ms=elapsed,details=meta,sha256=sha))
    for engine in clis:
        assert len({v['sha256'] for v in data[engine]})==1
    medians=[statistics.median(v['ms'] for v in data[k]) for k in clis]
    summary[name]['median_ms']=medians
    summary[name]['delta_percent']=(medians[1]/medians[0]-1)*100
    print(name,medians,summary[name]['delta_percent'],flush=True)
    (out/'timings.json').write_text(json.dumps(summary,indent=2)+'\n')

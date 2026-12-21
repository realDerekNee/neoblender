"""Run the R8 common 45 and the separate six tiny-light gates on native defaults. No timing."""
import json, os, sys, subprocess as sp, hashlib, shutil
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.append(str(root/'.integrate'))
sys.path.insert(0,str(root/'bench/integrated'))
from locked import inside, quiet, REPORT
if sys.argv[1:2]==['--check-only']:
    from check_only13 import tests_only
    binary,inp,folder,device=sys.argv[2:]
    assert Path(binary)==root/'.integrate/rc15/probes/.audit/integrated14' and device=='metal'
    # No performance values leave this validation path, including CPU overhead.
    check=quiet.competing
    quiet.competing=lambda *args,**kw: tests_only(check(*args,**kw))
    sys.exit(inside([binary,inp,folder,device],os.environ['INTEGRATED_LOCK_OWNER']))
pkg=root/'.integrate/rc15/probes/bench/physics'
sys.path.insert(0,str(pkg))
from build import build as compile_probe, work
from fixtures import build
from profiles import authored, needle_cases, PORT60, FLAGS, validate_transport
from score import metrics, save

output=REPORT/'integrated/r14/final2/post-r10'
sha=(output/'revision.txt').read_text().strip()
sp.run(['git','diff','--quiet',sha,'HEAD','--','crates','Cargo.lock','Cargo.toml'],cwd=root,check=True)
name='integrated14'
if 'build' in sys.argv:
    for seed in (233,9941):
        f='cornell-'+str(seed)+'.f32'
        shutil.copy(root/'.integrate/.audit'/f,work/f)
    adapter=compile_probe(name,revision=sha,source_repo=root)
    validate_transport(adapter,['physics','product'])
    assert adapter=='native-r7'
    (output/'receipt.json').write_text(json.dumps(dict(head=sha,adapter=adapter,audit='7dedd70a',
        sha256=hashlib.sha256((work/name).read_bytes()).hexdigest()),indent=2))
receipt=json.loads((output/'receipt.json').read_text())
assert sha==receipt['head']==(work/(name+'.sha')).read_text().strip()
assert hashlib.sha256((work/name).read_bytes()).hexdigest()==receipt['sha256']
ok=True
for device in ('cpu','metal'):
    if device not in sys.argv: continue
    for profile in ('product','physics'):
        label=device+'-'+profile
        p=output/label/name
        p.mkdir(exist_ok=False,parents=True)
        data=build()
        common=set(data['cases'])
        data['cases']=authored({**data['cases'],**needle_cases()})
        for c in data['cases'].values(): c['denoise']=False
        (p/'inputs.json').write_text(json.dumps(data))
        env={k:v for k,v in os.environ.items() if not k.startswith(('NB_','HB_','BENCH_'))}
        env['RAYON_NUM_THREADS']='4'
        if device=='metal':
            env.update(NB_RENDER_CORE='1',NB_WAVEFRONT='1')
        for pair in FLAGS[profile].split():
            k,v=pair.split('=');env['NB_'+k]=v
        (p/'settings.json').write_text(json.dumps({k:v for k,v in env.items() if k.startswith('NB_')}))
        (p/'revision.txt').write_text(sha+'\n')
        cmd=[(work/name).resolve(), p/'inputs.json',p,device]
        if device=='metal':
            cmd=[sys.executable,Path(__file__).resolve(),'--check-only',*cmd]
        for attempt in range(1):
            run=sp.run(cmd,capture_output=True,text=True,env=env)
            if device!='metal' or run.returncode!=75 or ' lock ' in run.stderr or 'Discard: other processes' not in run.stderr or attempt==3:break
            (p/f'refused-before-launch-{attempt}.log').write_text(run.stderr)
            import time
            if time.time()+43>=min(quiet.LOCK.stat().st_mtime+540,float(os.environ['INTEGRATED_STOP_AT'])):break
            time.sleep(3)
        (p/'run.log').write_text(run.stderr)
        run.check_returncode()
        (p/'data.jsonl').write_text(run.stdout)
        records=[json.loads(l) for l in run.stdout.splitlines()]
        images=[r for r in records if 'name' in r]
        assert len(images)==len(data['cases']) and len(records)==len(images)+24
        for r in images:
            c=data['cases'][r['name']]
            assert (r['device'],r['spp'],r['seed'],r['denoiser'])==(device,c['spp'],c['seed'],'none'),r
        core=metrics(p,selected=common,port_control=PORT60)
        small=[r for r in metrics(p,selected=set(needle_cases())) if not r['check'].startswith('recip_')]
        for key,rows,n in [('common',core,45),('needle',small,6)]:
            assert len(rows)==n and len(set(r['check'] for r in rows))==n
            ok = ok and all(r['passed'] for r in rows)
            save(output/(label+'-'+key+'.csv'),rows)
            print(label,key,sum(r['passed'] for r in rows),'/',n,[(r['check'],r['value']) for r in rows if not r['passed']],flush=True)

assert ok, 'inspect R10 common/needle scores'

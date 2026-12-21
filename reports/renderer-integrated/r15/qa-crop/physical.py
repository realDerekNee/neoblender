"""Rerun the two CPU profiles with the same harness. Only the CPU energy fix is applied."""
from pathlib import Path
import hashlib,json,csv,sys,subprocess as sp,os,shutil
r=Path(__file__).resolve().parent
w=Path('.integrate/rr15')
src=w/'probes/.audit/src'
base=r.parent/'post-r10'
tree=w/'cpu-qa-physics'
patch=r.parent/'window/intrinsic-energy.patch'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
original=(base/'revision.txt').read_text().strip()
head=(r.parent/'revision.txt').read_text().strip()
sp.run(['git','diff','--quiet',original,head,'--','crates','Cargo.lock','Cargo.toml'],check=True)
assert digest(w/'probes/.audit/integratedR15')==json.loads((base/'receipt.json').read_text())['sha256']
if not tree.exists():
    shutil.copytree(src,tree)
    sp.run(['git','apply','--directory='+str(tree),patch],check=True)
altered='crates/neoblender-render/src/pathtracer.rs'
assert [x.relative_to(src).as_posix() for x in src.rglob('*') if x.is_file() and x.read_bytes()!=(tree/x.relative_to(src)).read_bytes()]==[altered]
sp.run(['git','apply','--reverse','--check','--directory='+str(tree),patch],check=True)
target=w/'cpu-check-target'
env={k:v for k,v in os.environ.items() if not k.startswith(('NB_','HB_','BENCH_','PHYS_'))}
env.update(CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='16',CARGO_PROFILE_RELEASE_OPT_LEVEL='2',CARGO_TARGET_DIR=str(target.resolve()),RAYON_NUM_THREADS='4')
binary=target/'release/physics_probe'
sp.run(['cargo','build','--release','--offline','--locked','-p','neoblender-render','--bin','physics_probe','-j','3'],cwd=tree,env=env,check=True)
binary=binary.resolve()
src=src.resolve()
tree=tree.resolve()
pkg=w/'probes/bench/physics'
pkg=pkg.resolve()
sys.path.insert(0,str(pkg))
from fixtures import build
from profiles import authored,needle_cases,PORT60,FLAGS
from score import metrics,save
meta=dict(base=head,binary=digest(binary),patch=digest(patch),src=digest(src/altered),applied=digest(tree/altered),gate=digest(pkg/'score.py'),profiles={})
common=set(build()['cases'])
for profile in ('product','physics'):
    label='cpu-'+profile
    fixture=base/label/'integratedR15'
    out=r/label/'cpu-candidate'
    out.mkdir(parents=True)
    files={}
    for file in ('inputs.json','settings.json'):
        shutil.copyfile(fixture/file,out/file)
        files[file]=digest(out/file)
    data=json.loads((out/'inputs.json').read_text())
    flags=json.loads((out/'settings.json').read_text())
    assert set(data['cases'])==common|set(needle_cases())
    assert flags=={'NB_'+item.split('=')[0]:item.split('=')[1] for item in FLAGS[profile].split()}
    run=sp.run([binary,out/'inputs.json',out,'cpu'],env=dict(env,**flags),capture_output=True,check=True)
    (out/'data.jsonl').write_bytes(run.stdout)
    (out/'run.log').write_bytes(run.stderr)
    recs=[json.loads(line) for line in run.stdout.splitlines()]
    images=[x for x in recs if 'name' in x]
    assert len(images)==len(data['cases']) and len(recs)==len(images)+24
    for x in images:
        c=data['cases'][x['name']]
        assert (x['device'],x['spp'],x['seed'],x['denoiser'])==('cpu',c['spp'],c['seed'],'none')
    files['raw']={f.name:digest(f) for f in out.glob('*.f32')}
    files['delta']=[file for file,s in files['raw'].items() if digest(fixture/file)!=s]
    meta['profiles'][label]=files
    core=metrics(out,selected=common,port_control=PORT60)
    lights=[x for x in metrics(out,selected=set(needle_cases())) if not x['check'].startswith('recip_')]
    for key,rows,n in [('common',core,45),('needle',lights,6)]:
        save(r/(label+'-'+key+'.csv'),rows)
        with (base/(label+'-'+key+'.csv')).open() as f:
            control={x['check']:x for x in csv.DictReader(f)}
        assert len(rows)==n==len(control)
        assert {x['check'] for x in rows}==set(control)
        for x in rows:
            assert float(x['limit'])==float(control[x['check']]['limit'])
        print(label,key,sum(x['passed'] for x in rows),'/',n,'changed raw',files['delta'],flush=True)
(r/'physical.json').write_text(json.dumps(meta,indent=2)+'\n')

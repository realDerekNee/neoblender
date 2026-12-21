"""Isolate 79a4157b after the R1 cutoff. Never switch HEAD. Stage all compilation output on the private RAM volume."""
import json,csv,hashlib,subprocess as sp,os,shutil,sys
from pathlib import Path
r=Path(__file__).resolve().parent
w=Path('.integrate/rr17').resolve()
ram=w/'ram-input'
assert __debug__ and ram.is_mount() and str(ram)==json.loads((w/'ram.json').read_text())['path']
assert shutil.disk_usage(w).free>760*2**20
st={e['name']:e['tree'] for e in csv.DictReader((r/'stages.csv').open())}
def git(*a,**kw):return sp.check_output(['git',*a],**kw)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert git('branch','--show-current').strip()==b'explore/renderer-integrated'
ref='79a4157bebd7290c5c049b7f1ebcbc71731b3a5c'
sp.check_call(['git','merge-base','--is-ancestor',ref,'origin/explore/lagging-speed'])
a=git('rev-parse',ref+'^{tree}').decode().strip()
previous=json.loads((r/'builds/speedR1.json').read_text())
assert git('rev-parse',ref+'^').decode().strip()==previous['source']
st['parent']=previous['tree']
changed=git('diff','--name-only',st['parent'],a).decode().splitlines()
assert changed==['crates/neoblender-render/src/metal_pt.metal','crates/neoblender-render/src/metal_pt.rs']
patch=git('diff','--binary',st['parent'],a,'--','bench','crates')
for tag,tree in [('speedFc',a)]:
    print('tree',tag,tree,flush=True)
    dest=ram/tag
    src=dest/'src'
    path=dest/'bin'
    assert shutil.disk_usage(ram).free>600*2**20
    if not src.exists():
        src.mkdir(parents=True)
        archive=git('archive',tree,'Cargo.toml','Cargo.lock','crates','bench','interop','neoblender_bridge','blender_bridge','examples','profiles','README.md','README.zh-CN.md','SKILL.md','llms.txt','docs','grammar')
        sp.run(['tar','-xf','-','-C',src],input=archive,check=True)
    path.mkdir(exist_ok=True)
    for row in git('ls-tree','-r',tree,'--','crates','bench','Cargo.toml','Cargo.lock').decode().splitlines():
        h,n=row.split('\t',1)
        d=(src/n).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(d)).encode()+b'\0'+d).hexdigest()==h.split()[-1],n
    target=ram/'fcbuild'
    env=dict(os.environ,CARGO_TARGET_DIR=str(target),CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',RAYON_NUM_THREADS='4',NEOBLENDER_DAEMON='0',TMPDIR=str(ram))
    cmd=['cargo','build','--release','--workspace','--locked','--offline','-j3','--features','neoblender-render/huge-scenes,neoblender-render/bench-linear','--bins',*(a for e in ['production','gpu_bench','volume_ir','volume_frames','instanced'] for a in ('--example',e)),'--message-format=json']
    with (dest/'result.jsonl').open('w') as fp:sp.run(cmd,env=env,cwd=src,stdout=fp,check=True)
    hashes={}
    for t in ('production','gpu_bench','instanced','volume_ir','volume_frames'):
        f=target/'release/examples'/t
        hashes[t]=sha(f)
        shutil.copy2(f,path/t)
        assert sha(path/t)==hashes[t]
    flags={o['target']['name']:o['features'] for o in map(json.loads,(dest/'result.jsonl').read_text().splitlines()) if o.get('reason')=='compiler-artifact' and o['target']['name'] in hashes}
    assert flags.keys()==hashes.keys() and all({'huge-scenes','bench-linear'}<=set(v) for v in flags.values())
    rec=dict(stage=tag,tree=tree,parent=st['parent'],source=git('rev-parse',ref).decode().strip(),cmd=cmd,sha256=hashes,features=flags,patch_sha256=hashlib.sha256(patch).hexdigest())
    assert shutil.disk_usage(w).free>680*2**20
    (r/'builds'/(tag+'.json')).write_text(json.dumps(rec,indent=2)+'\n')
    print('built',tag,shutil.disk_usage(ram).free//2**20,flush=True)

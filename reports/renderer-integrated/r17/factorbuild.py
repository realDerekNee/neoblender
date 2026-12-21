"""Factorial diagnostic for inactive specialization. No branch writes or score eligibility."""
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
orig=st['clock']
new=st['directional']
host='crates/neoblender-render/src/metal_pt.rs'
shader='crates/neoblender-render/src/metal_pt.metal'
assert set(git('diff','--name-only',orig,new).decode().splitlines())=={host,shader}
assert git('diff','--stat',orig,st['tests'],'--','crates')==b''
expected=b'fc.setConstantValue_type_atIndex(NonNull::from(&shade.directional).cast(), MTLDataType::Bool, 19);'
for tag in ('hostOnly','shaderOnly'):
    idx=ram/(tag+'.index')
    assert not idx.exists()
    env=dict(os.environ,GIT_INDEX_FILE=str(idx))
    git('read-tree',orig,env=env)
    name=host if tag=='hostOnly' else shader
    data=git('show',new+':'+name)
    if tag=='hostOnly':
        # The old shader has no index 19. Do not bind an undefined input.
        # This binary must never run the directional mode.
        assert data.count(expected)==1
        data=data.replace(expected,b'assert!(!shade.directional, "diagnostic requires disabled specialization");')
    else:
        # The old host leaves the optional function constant undefined.
        assert b'is_function_constant_defined(FC_WF_DIRECTIONAL) && FC_WF_DIRECTIONAL' in data
    obj=git('hash-object','-w','--stdin',input=data).decode().strip()
    git('update-index','--add','--cacheinfo','100644,'+obj+','+name,env=env)
    tree=git('write-tree',env=env).decode().strip()
    assert git('diff','--name-only',orig,tree).decode().strip()==name
    patch=git('diff','--binary',orig,tree)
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
    rec=dict(stage=tag,tree=tree,parent=orig,source=new,diagnostic_only=True,cmd=cmd,sha256=hashes,features=flags,patch_sha256=hashlib.sha256(patch).hexdigest())
    assert shutil.disk_usage(w).free>680*2**20
    (r/'builds'/(tag+'.json')).write_text(json.dumps(rec,indent=2)+'\n')
    print('built',tag,shutil.disk_usage(ram).free//2**20,flush=True)

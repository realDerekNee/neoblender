"""One isolated build root, exact stage trees and stable compiler settings."""
from pathlib import Path
import hashlib,sys,os,subprocess as sp,csv,json,shutil,time
r=Path(__file__).resolve().parent
w=Path('.integrate/rr19').resolve();work=w/'src'
st={x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*a):return sp.check_output(['git',*a])
assert git('branch','--show-current').strip()==b'explore/renderer-integrated'
def install(k):
 tree=st[k]
 if not work.exists():
    work.mkdir()
    ar=git('archive',tree,'Cargo.toml','Cargo.lock','crates','bench','interop','neoblender_bridge','blender_bridge','examples','profiles','README.md','README.zh-CN.md','SKILL.md','llms.txt','docs','grammar')
    sp.run(['tar','-x','-C',work],input=ar,check=True)
 else:
    prior=(w/'current').read_text().strip()
    for f in git('diff','--name-only',prior,tree,'--','crates','bench','Cargo.lock','Cargo.toml').decode().splitlines():
        p=work/f
        assert work in p.resolve().parents and not p.is_symlink()
        if not git('ls-tree',tree,'--',f):
            assert p.read_bytes()==git('show',prior+':'+f)
            p.unlink()
            continue
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(git('show',tree+':'+f))
 (w/'current').write_text(tree+'\n')
 for line in git('ls-tree','-r',tree,'--','crates','bench','Cargo.toml','Cargo.lock').decode().splitlines():
    header,f=line.split('\t',1)
    data=(work/f).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==header.split()[-1],f
def build(k):
 b=w/'bin'/k
 if (b/'build.json').exists():
    assert json.loads((b/'build.json').read_text())['tree']==st[k]
    install(k)
    return
 print(time.ctime(),'BUILD',k,shutil.disk_usage(w).free//2**20,flush=True)
 assert shutil.disk_usage(w).free>8*2**30
 install(k)
 b.mkdir(parents=True,exist_ok=True)
 env=dict(os.environ,CARGO_TARGET_DIR=str(w/'cargo'),CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',RAYON_NUM_THREADS='4',NEOBLENDER_DAEMON='0')
 args=['--release','--workspace','--locked','--offline','-j3','--features','neoblender-render/huge-scenes,neoblender-render/bench-linear']
 examples=['production','gpu_bench','volume_ir','volume_frames','instanced']
 cmd=['cargo','build',*args,'--bins',*(z for m in examples for z in ('--example',m)),'--message-format=json']
 with (w/(k+'.jsonl')).open('w') as fp:sp.run(cmd,env=env,cwd=work,stdout=fp,check=True)
 names=set(examples+['neoblender','neoblender_render'])
 feats={a['target']['name']:a['features'] for a in map(json.loads,(w/(k+'.jsonl')).read_text().splitlines()) if a.get('reason')=='compiler-artifact' and a['target']['name'] in names}
 assert set(feats)==names and all({'huge-scenes','bench-linear'}<=set(v) for t,v in feats.items() if t!='neoblender')
 hashes={}
 for t in examples+['neoblender','libnbmesh.dylib']:
    f=Path('target/release/libnbmesh.dylib') if t.endswith('.dylib') else w/'cargo/release'/('examples' if t in examples else '')/t
    hashes[t]=digest(f)
    twin=next((d/t for d in (w/'bin').iterdir() if d!=b and (d/'build.json').is_file() and json.loads((d/'build.json').read_text())['sha256'][t]==hashes[t]),None)
    if twin:os.link(twin,b/t)
    else:shutil.copy2(f,b/t)
    assert digest(b/t)==hashes[t]
 rec=dict(stage=k,tree=st[k],cmd=cmd,sha256=hashes,features=feats)
 (b/'build.json').write_text(json.dumps(rec,indent=2)+'\n')
 (r/'builds').mkdir(exist_ok=True)
 shutil.copyfile(b/'build.json',r/'builds'/(k+'.json'))
 print(time.ctime(),'DONE',k,flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:
    build(name)
    assert (w/'current').read_text().strip()==st[name]
    dest=work/'target/release'
    (dest/'examples').mkdir(exist_ok=True,parents=True)
    for exe in ('instanced','production','gpu_bench','libnbmesh.dylib','volume_ir','volume_frames'):
        p=dest/exe if exe.endswith('dylib') else dest/'examples'/exe
        if p.is_symlink():p.unlink()
        assert not p.exists()
        p.symlink_to(w/'bin'/name/exe)

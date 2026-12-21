"""Rebuild in the isolated source copy, verify the linked CLI, read the same animation BVH from Rust."""
from edit19 import *
import json
stage,=sys.argv[1:]
assert stage in ('sensor','visibleSerial') and (w/'current').read_text().strip()
spec=json.loads((r/f'builds/{stage}.json').read_text())
assert (w/'current').read_text().strip()==spec['tree'] and git('branch','--show-current').strip()==b'explore/renderer-integrated'
assert shutil.disk_usage(w).free>12*2**30
case=w/'pose-check'
cargo=w/'cargo'
src=w/'src'
assert not list((w/'tmp').glob('frames-*')), 'let serial recording finish before building'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
tree=spec['tree']
for line in git('ls-tree','-r',tree,'--','crates','Cargo.toml','Cargo.lock').decode().splitlines():
    key,f=line.split('\t',1)
    body=(src/f).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()==key.split()[-1],f
case.mkdir(exist_ok=True)
env=dict(os.environ,CARGO_TARGET_DIR=str(cargo),CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',RAYON_NUM_THREADS='4',TMPDIR=str(case))
data=sp.check_output(spec['cmd'],cwd=src,env=env)
jobs=[x for x in map(json.loads,data.splitlines()) if x.get('reason')=='compiler-artifact']
cli=cargo/'release/neoblender'
assert sha(cli)==spec['sha256']['neoblender'], 'different CLI after rebuilding, check compiler flags'
exe=case/('eval-'+stage)
cmd=['rustc','--edition=2021','--crate-name','pose19',str(r/'pose19.rs'),'-C','opt-level=1','-C','panic=abort','-L','dependency='+str(cargo/'release/deps'),'-o',str(exe)]
artifacts={}
for lib in ['neoblender_render','neoblender_kernel','neoblender_ir','serde_json']:
    f,=[Path(s) for x in jobs if x['target']['name']==lib for s in x['filenames'] if s.endswith('.rlib')]
    artifacts[lib]=sha(f)
    cmd.extend(['--extern',lib+'='+str(f)])
sp.run(cmd,env=env,check=True)
ir=Path('.integrate/rr15/film13/scene.json')
assert sha(ir)==json.loads((r/'evidence/serialC/source.json').read_text())['inputs'][str(ir)]
state=json.loads(sp.check_output([str(exe),str(ir)],env=env))
assert len(state['poses'])==181 and len(state['visibility'])==2
state.update(stage=stage,tree=tree,cli=sha(cli),libs=artifacts,ir=sha(ir),checker=sha(r/'pose19.rs'))
print(stage,state['visibility'],flush=True)
(r/f'poses-{stage}.json').write_text(json.dumps(state,separators=(',',':'))+'\n')

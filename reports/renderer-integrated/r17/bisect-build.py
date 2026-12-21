from common17 import *
import subprocess as sp
cache=w/'ram-input/regression'
assert cache.parent.is_mount()
cache.mkdir(exist_ok=True)
assert (r/'qa/ready').exists()
env=dict(os.environ,CARGO_TARGET_DIR=str(w/'cargo'),CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8')
for tag in sys.argv[1:]:
    branch=cache/tag
    branch.mkdir()
    ar=sp.check_output(['git','archive',stages[tag],'Cargo.lock','Cargo.toml','crates','bench','examples','profiles'])
    sp.run(['tar','-x','-C',branch],input=ar,check=True)
    records=sp.check_output('cargo test --workspace --release --features neoblender-render/huge-scenes,neoblender-render/bench-linear --locked --offline -j3 --lib -p neoblender-render --no-run --message-format=json'.replace('--workspace ','').split(),cwd=branch,env=env,text=True)
    target,=[e['executable'] for e in map(json.loads,records.splitlines()) if e.get('executable') and e['target']['name']=='neoblender_render' and e['profile']['test']]
    shutil.copy2(target,branch/'render-test')
    l.write(dict(tree=stages[tag],sha256=l.digest(branch/'render-test')),r/'builds'/('test-'+tag+'.json'))

"""Build minimal branch-specific probes, leaving source trees untouched."""
from pathlib import Path
import subprocess as sp, os, shutil, sys, tarfile, io

here=Path(__file__).resolve().parent
os.chdir(here.parents[1])
work=Path('.audit')
work.mkdir(exist_ok=True)
refs={r.split('/')[-1]:s for r,s in (x.split() for x in (here/os.getenv('PHYS_REFS','heads.txt')).read_text().splitlines())}

def build(name,custom=None,revision=None,source_repo=None,*,timed=False):
    git = ["git", "-C", str(source_repo or ".")]
    adapter = "legacy"
    sha=revision or {'candidate':'HEAD','fixed-core':'bb17d29','rebased-core':refs['renderer-core'],**refs}[name]
    sha=sp.check_output(git+['rev-parse','--verify','--end-of-options',sha+'^{commit}'],text=True).strip()
    out=work/'src'
    if out.exists(): shutil.rmtree(out)
    ar=sp.check_output(git+['archive',sha+':crates'])
    with tarfile.open(fileobj=io.BytesIO(ar)) as t: t.extractall(out/'crates',filter='data')
    for f in ('Cargo.toml','Cargo.lock'): (out/f).write_bytes(sp.check_output(git+['show',sha+':'+f]))
    if name=='rebased-core' and not revision:
        diff=sp.check_output(['git','diff','8e5dc4d','bb17d29','--','crates'])
        sp.run(['git','apply','--directory='+str(out),'-'],input=diff,check=True)
        assert 'L_STRAIGHT' in (out/'crates/neoblender-render/src/metal_pt.metal').read_text()
        rs=(out/'crates/neoblender-render/src/pathtracer.rs').read_text()
        assert all(k in rs for k in ['StraightThrough','fog_transmittance','lens_in_scene_units'])
    src=out/'crates/neoblender-render/src'
    for f in (src/'lib.rs',src.parent/'build.rs',out/'crates/neoblender-ir/src/lib.rs'): f.touch()
    p=src/'pathtracer.rs'
    s=p.read_text()
    if revision:
        from adapter import specialize
        adapter = specialize(src)
    # Capture final linear beauty immediately before the 8-bit transform.
    mark='let view = opts.view;'
    start=s.index('fn finish_render(')
    i=s.index(mark,start)
    capture = '''if let Ok(path)=std::env::var("PHYS_HDR") {
        let bytes:Vec<u8>=final_hdr.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(path,bytes).unwrap();
    }
    '''
    if timed:
        capture = ' *PHYS_FILM.lock().unwrap() = Some(final_hdr.to_vec());\n    '
        s += '''
static PHYS_FILM: std::sync::Mutex<Option<Vec<[f32; 3]>>> = std::sync::Mutex::new(None);
pub fn physics_film() -> Vec<[f32; 3]> { PHYS_FILM.lock().unwrap().take().unwrap() }
'''
    s = s[:i]+capture+s[i:]
    p.write_text(s+'\n'+(here/'closure.rs').read_text())
    (src/'bin').mkdir(exist_ok=True)
    manifest=src.parent/'Cargo.toml'
    manifest.write_text(manifest.read_text().replace('[dependencies]', '[dependencies]\nserde.workspace = true'))
    if name=='render-studio' or revision:
        # The unused DSL SVG example pulls in resvg. Keep only the two crates under test.
        root=out/'Cargo.toml'
        root.write_text('[workspace]\nresolver="2"\nmembers=["crates/neoblender-ir","crates/neoblender-render"]\n[workspace.package]'+root.read_text().split('[workspace.package]')[1])
        m=manifest.read_text()
        manifest.write_text(m[:m.index('[dev-dependencies]')]+m[m.index('[target.'):])
    probe = custom or (here/'probe.rs').read_text()
    if timed:
        probe = probe[:probe.index('        std::env::set_var("PHYS_HDR"')] + (here/'timing.rs').read_text()
    (src/'bin/physics_probe.rs').write_text(probe)
    if custom: name+=('-prepared' if name=='production-scenes' else '-motion')
    env=dict(os.environ,CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='16',
             CARGO_PROFILE_RELEASE_OPT_LEVEL='2',CARGO_TARGET_DIR=str(work.resolve()/'target'))
    sp.run(['cargo','build','--release','--offline','-p','neoblender-render','--bin','physics_probe','-j','5'],cwd=out,env=env,check=True)
    shutil.copy(work/'target/release/physics_probe',work/name)
    (work/(name+'.sha')).write_text(sha+'\n')
    return adapter
if __name__=='__main__':
    for name in sys.argv[1:] or refs: build(name)

"""Build the integrated commit with the same input adapter as R9. No shader edits."""
from pathlib import Path
import hashlib, os, shutil, subprocess as sp, sys, tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REV="d4b69a442f04b012b2b04eb5f411d219305547f7"
WORK=ROOT/"target/r10"
OUT=HERE/"measurements"
SRC=WORK/"base"
PROBE="p"+REV[:10]
AUDIT=ROOT/".audit"
R9=HERE.parent/"r9"
ARCH=ROOT/"target/r9"
FIFO=HERE.parent/"gpu_fifo.py"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def snapshot(folder,rev):
    folder.mkdir(parents=True,exist_ok=True)
    with sp.Popen(["git","archive",rev+":crates"],stdout=sp.PIPE,cwd=ROOT) as p:
        with tarfile.open(fileobj=p.stdout,mode="r|") as archive:
            archive.extractall(folder/"crates",filter="data")
        assert p.wait()==0
    for name in ("Cargo.toml","Cargo.lock","bench/core/dial.nb","bench/core/panels.nb","bench/core/precision.nb","bench/core/precision_m.nb","bench/scenes/q02_caustics.nb"):
        path=folder/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(sp.check_output(["git","show",rev+":"+name],cwd=ROOT))
    for p in folder.glob("crates/*/src/lib.rs"):
        p.touch()


def instrument(folder):
    d=folder/"crates/neoblender-render"
    # A one-way measurement hook reads the integrated renderer's own bench-linear buffer.
    cpu=d/"src/pathtracer.rs"
    code=cpu.read_text()
    assert "pub fn arm_linear_capture" in code and "pub fn physics_brdf" not in code
    cpu.write_text(code+"\n"+(HERE.parent/"closure.rs").read_text())
    (d/"src/lib.rs").touch()
    (d/"build.rs").touch()
    (folder/"crates/neoblender-ir/src/lib.rs").touch()
    manifest=d/"Cargo.toml"
    manifest.write_text(manifest.read_text().replace("[dev-dependencies]","[dev-dependencies]\nserde.workspace = true"))
    q=(HERE.parent/"probe.rs").read_text()
    q=q.replace("let (scene, frame) = setup(v);", """let (mut scene, frame) = setup(v);
        if let Some(settings) = inputs.get("cycles").filter(|_| v.get("cycles").is_none()) {
            scene.cycles=Some(from_value(settings.clone()).unwrap());
        }""")
    mark="        let (_, stats) = render_pathtrace_with_stats(&scene, &frame, &opts);"
    assert q.count(mark)==1 and "let (mut scene, frame)" in q
    q=q.replace(mark,'''        use neoblender_render::pathtracer::{arm_linear_capture,take_linear_capture,PreparedMetalStill,ScatterProfile};
        let mut profiles = std::collections::BTreeMap::new();
        for (key,ob) in v["objects"].as_object().unwrap() {
            if ob["node"]=="sss" {
                let scale=(ob["scale"].as_f64().unwrap()/v["metres"].as_f64().unwrap()) as f32;
                // R9 legacy SSS refracts through the incident VNDF. The integrated API
                // needs RefractiveWalk explicitly and uses material names, not IDs.
                scene.materials.get_mut(key).unwrap().name=key.clone();
                profiles.insert(key.clone(),ScatterProfile::RefractiveWalk {
                    radius:[scale,scale*0.2,scale*0.1],weight:ob["sss"].as_f64().unwrap() as f32,
                });
            }
        }
        arm_linear_capture();
        let (_,stats)=if profiles.is_empty() {
            render_pathtrace_with_stats(&scene,&frame,&opts)
        } else {
            PreparedMetalStill::new(&scene,&frame,&opts,[0.;2],0.,&[]).unwrap()
                .with_scattering(&profiles).unwrap().render(opts.samples,opts.seed,false).unwrap()
        };
        let film=take_linear_capture().expect("expected final scene-linear RGB");
        let bytes:Vec<u8>=film.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&path,bytes).unwrap();''')
    (d/"examples/audit10.rs").write_text(q)


def compile_probe(rev,folder,binary):
    if not (folder/"Cargo.toml").exists():
        snapshot(folder,rev)
    if not (folder/"crates/neoblender-render/examples/audit10.rs").exists():
        instrument(folder)
    sp.run(["cargo","build","--offline","--release","-j","4","-p","neoblender-render","--example",
            "audit10","--features","bench-linear"],cwd=folder,check=True)
    path=Path(os.environ["CARGO_TARGET_DIR"])/"release/examples/audit10"
    shutil.copyfile(path,binary)
    binary.chmod(0o755)
    binary.with_suffix(".sha").write_text(rev+"\n")
    print(rev,sha(binary))


if __name__=="__main__":
    if "snapshot" in sys.argv: snapshot(SRC,REV)
    if "compile" in sys.argv:
        target=WORK/"probe"
        if not target.exists():
            shutil.copytree(SRC,target)
        compile_probe(REV,target,AUDIT/PROBE)

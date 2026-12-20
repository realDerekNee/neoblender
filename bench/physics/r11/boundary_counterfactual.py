"""Negative control for bit aliasing. Build only in a disposable snapshot, never on a branch."""
from pathlib import Path
import os
import shutil
import subprocess as sp
import sys
from drive import C, STAGE, OUTPUT, git, snapshot, lease, dump, footprint, sha
from compare import js
from normal import probe
from tree_probe import replace

BASE="1458ecdc802da8571b0c753793793767eefe1b62"
PATCH="eca6269736317f8fca738a2e87587519c88c8732"


def build(bit,experiment):
    if bit not in (28,29): raise ValueError(bit)
    assert Path(os.environ["CARGO_TARGET_DIR"]).resolve()==STAGE/"target"
    footprint()
    temp=STAGE/"boundary"/experiment
    code=temp/"src"
    snapshot(code,BASE)
    root=code/C
    def original(file):
        return git("show",PATCH+":"+C+"/"+file)
    def insert(file,key,block):
        p=root/file
        p.write_text(replace(p.read_text(),key,block+key))
    def snippet(file,start,end):
        full=original(file)
        pos=full.index(start)
        return full[pos:full.index(end,pos)]
    # Port the ordinary prepared-material route only. Keep integrated gloss and exit_layer.
    example="examples/production.rs"
    insert(example,'    for (name, mat) in spec["materials"].as_object().unwrap() {',
           '    let mut hard_normal_boundaries = std::collections::BTreeSet::new();\n')
    insert(example,'        if let Some(curve) = mat.get("facing_table") {',
           '        if mat["use_bump_map_correction"] == false { hard_normal_boundaries.insert(name.clone()); }\n')
    insert(example,'                .with_filtered_bump(&filtered)',
           '                .with_hard_normal_boundaries(&hard_normal_boundaries)\n')
    prep="src/pathtracer/prepared.rs"
    insert(prep,'    /// For subpixel displacement',
           snippet(prep,'    pub fn with_hard_normal_boundaries','    /// For subpixel displacement'))
    host="src/metal_pt.rs"
    insert(host,'const MATERIAL_TINTED_GLOSS:',f'const HARD_NORMAL_BOUNDARY: u32 = 1 << {bit};\n')
    insert(host,'    no_shadow: Vec<usize>,','    hard_normal_boundaries: Vec<usize>,\n')
    insert(host,'    pub(crate) fn set_no_shadow(',
           snippet(host,'    pub(crate) fn set_hard_normal_boundaries','    pub(crate) fn clear_shadow_ramps'))
    insert(host,'        for &index in &state.no_shadow {',
           '        for &index in &state.hard_normal_boundaries { mats[index].flags |= HARD_NORMAL_BOUNDARY; }\n')
    path="src/metal_pt.metal"
    insert(path,'inline float4 eval_closure(thread const Closure &c,',
           snippet(path,'constant uint HARD_NORMAL_BOUNDARY','inline float4 eval_closure').replace("1u << 29",f"1u << {bit}"))
    insert(path,'        if (reflection>0.f) {',
           snippet(path,'        // Height fields carry their own reference.','        if (reflection>0.f) {')
           .replace("cl.directional","use_directional(cl)"))
    f=root/path
    text=replace(f.read_text(),'float bump_visibility(float3 reference,float3 normal,float3 wo)',
                 'float bump_visibility(float3 reference,float3 normal,float3 wo,bool smooth=true)')
    text=replace(text,'if (abs(alignment)>=1.f || abs(z)>=1.f)','if (!smooth || abs(alignment)>=1.f || abs(z)>=1.f)')
    text=replace(text,'l.eta==0.f ? bump_visibility(l.tint,n,wo)','l.eta<=0.f ? bump_visibility(l.tint,n,wo,l.eta==0.f)')
    assert 'if (use_directional(c) || kind == K_COAT)' in text
    f.write_text(text)
    for name in ("build.rs","src/lib.rs"): (root/name).touch()
    sp.run(["cargo","build","--locked","--offline","-j","4","--release","-p","neoblender-render",
            "--example","production"],cwd=code,check=True)
    binary=temp/"production"
    shutil.copy(STAGE/"target/release/examples/production",binary)
    from library import measure
    digest,size,metal=measure(binary,f.read_bytes())
    out=OUTPUT/"boundary"/experiment
    out.mkdir(exist_ok=True,parents=True)
    dump(out/"source.json",dict(integration=BASE,partial_port=PATCH,diagnostic_only=True,boundary_bit=bit,
         probe=digest,metallib=metal,sources={k:sha(root/k) for k in (path,prep,host,example)}))
    footprint()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    for bit,name in [(29,"overlap"),(28,"distinct")]:
        if sys.argv[1]=="build":
            build(bit,name)
        else:
            lease()
            folder=OUTPUT/"boundary"/name
            binary=STAGE/"boundary"/name/"production"
            assert sha(binary)==js(folder/"source.json")["probe"]
            probe(binary,folder,name)

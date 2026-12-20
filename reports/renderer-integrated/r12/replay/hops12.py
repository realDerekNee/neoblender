"""Diagnostic-only build. Both render executables used for timing remain immutable."""
from pathlib import Path
import os, subprocess as sp, tarfile, io, hashlib
out=Path('../../neoblender-renderer/integrated/r12')
root=Path('.integrate/hop12')
src=root/'crates/neoblender-render/src'
head=(out/'revision.txt').read_text().strip()
assert head==sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
root.mkdir(parents=True,exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(sp.check_output(['git','archive',head,'crates','Cargo.toml','Cargo.lock']))) as archive:archive.extractall(root,filter='data')
def replace(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)
patch=[]
def put(p,s):
    import difflib
    name=str(p.relative_to(root))
    patch.extend(difflib.unified_diff(p.read_text().splitlines(True),s.splitlines(True),'a/'+name,'b/'+name))
    p.write_text(s)
p=src/'metal_pt.metal'
s=p.read_text()
a='    uint transparent_limit=P.transparency.y ? P.transparency.x : P.transport.transparent;'
k=s.index(a,s.index('inline bool path_step('))
s=s[:k]+'''    // Prepared Monster only. 3*i is the prefix before query i.
    uint cut = P.transport.pad1;
    uint first = 3u * (st.guard - 1u);
    if (cut <= first) return false;
'''+s[k:]
s=replace(s,'#ifdef NB_STAGE_HIT','''        if (cut == first + 1u) {
            st.L += h.hit ? float3(h.u, h.v, saturate(h.t)) : float3(0.f);
            return false;
        }
#ifdef NB_STAGE_HIT''')
a=s.index('inline bool path_step(');b=s.index('inline bool path_step(')+s[s.index('inline bool path_step('):].index('\n}\n')
segment=s[a:b]
assert segment.count(' : shadow_tr(')==3
segment=segment.replace(' : shadow_tr(', ' : cut == first + 2u ? 1.f : shadow_tr(')
s=s[:a]+segment+s[b:]
put(p,s)
p=src/'metal_pt.rs'
s=p.read_text()
s=replace(s,'    let mut pass_labels = Vec::new();','''    let mut pass_labels = Vec::new();
    static CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let step_cut = if let Ok(list) = std::env::var("NB_HOPS12") {
        assert!(!use_wf && limits.is_some() && !has_volume);
        let seq = CALL.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        list.split(',').nth(seq).expect("unexpected render call").parse::<u32>().unwrap()
    } else { 999u32 };
    params.transport.padding[1] = step_cut;
''')
s=replace(s,'pass_labels.push($label);','pass_labels.push(($label, $step));')
assert s.count('pass_labels.push(0usize);')==2
s=s.replace('pass_labels.push(0usize);','pass_labels.push((0usize, 0usize));')
s=replace(s,'        for (cb, label) in cbs.iter().zip(pass_labels) {\n            ms[label] += gpu_elapsed(std::slice::from_ref(cb), prev_end);','''        let mut hops = [[0f64; 5]; 64];
        assert_eq!(pass_labels.len() + guide_commands, cbs.len());
        for (cb, (label, step)) in cbs.iter().zip(pass_labels) {
            let elapsed = gpu_elapsed(std::slice::from_ref(cb), prev_end);
            ms[label] += elapsed;
            hops[step][label] += elapsed;''')
s=replace(s,'        eprintln!("hb: gpu WF isolated passes','''        eprintln!("HOPS_WF {:?}",hops);
        eprintln!("hb: gpu WF isolated passes''')
s=replace(s,'    let cbs = &passes.commands;','''    let cbs = &passes.commands;
    if std::env::var_os("NB_HOPS12").is_some() {
        let end = as_build_cb.as_ref().map_or(0.0, |cb| cb.GPUEndTime());
        let trace = &cbs[..cbs.len() - guide_commands];
        eprintln!("HOPS_FUSED {} {:.7} {}", step_cut, gpu_elapsed(trace, end), trace.len());
    }''')
put(p,s)
(out/'hop-probe.patch').write_text(''.join(patch))
sub=out/'hops';sub.mkdir(exist_ok=True)
(sub/'revision.txt').write_text(head+'\n')
env=dict(os.environ,CARGO_TARGET_DIR=str((root/'target').resolve()),CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='16')
sp.run(['cargo','build','--release','--offline','-j','3','-p','neoblender-render','--example','gpu_bench','--example','production'],check=True,cwd=root,env=env)
with (sub/'examples.sha256').open('w') as f:
    for n in ('gpu_bench','production'):
        a=root/'target/release/examples'/n
        f.write(hashlib.sha256(a.read_bytes()).hexdigest()+'  '+str(a)+'\n')

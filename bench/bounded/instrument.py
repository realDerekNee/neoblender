"""Add markers to private benchmark sources only, without changing dispatch or timers."""
from pathlib import Path
import sys

def mark(name, index='-1'):
    return ('{extern "C" {fn mark_gpu(index:i32, name:*const std::ffi::c_char);} unsafe{'
            'mark_gpu('+index+', std::ffi::CString::new(format!("'+name+'")).unwrap().as_ptr());}}\n')

def protected_control(root):
    """Reconstruct the 36 ms policy *inside* the new bounded benchmark.

    Keep the same dense-wave path cap and scratch allocations on both arms.
    No reference arm for visibility, serial paths or expensive wave grids.
    """
    path = Path(root)/'crates/neoblender-render/src/metal_budget.rs'
    source = path.read_text()
    def edit(before, after):
        nonlocal source
        assert source.count(before) == 1, before
        source = source.replace(before, after)

    edit('    history: Vec<f32>,', '    history: Vec<f32>,\n    reference: bool,')
    edit('            rate,', """            reference: wave && !costly && std::env::var_os("NB_COMPARE_R20").is_some(),
            rate,""")
    edit('        let mut predicted = 0.;', """        if self.reference {
            return max_rows;
        }
        let mut predicted = 0.;""")
    edit('        let cost = if ms.is_finite()', """        if self.reference && ms.is_finite() && ms > 0. {
            let current = self.rate.next / self.stride;
            if ms > 45. || ms < 27. && current == rows as usize {
                let fit = (rows as f64 * 36. / ms) as usize;
                let cap = (current * 2).min(self.rate.cap / self.stride).max(1);
                self.rate.next = fit.clamp(1, cap) * self.stride;
            }
            return;
        }
        let cost = if ms.is_finite()""")
    path.write_text(source)


def instrument(root):
    d=Path(root)/'crates/neoblender-render'
    def edit(path,needle,repl):
        p=d/path
        s=p.read_text()
        assert s.count(needle)==1,(needle,s.count(needle))
        p.write_text(s.replace(needle,repl))
    edit('build.rs','fn main() {','fn main() { println!("cargo:rustc-link-arg-examples={}",std::env::var("OBSERVER").unwrap());')
    for path,start in [('examples/production.rs','for i in 0..runs * chunks {'),('examples/gpu_bench.rs','for i in 0..runs.max(1) {'),('src/huge/instanced.rs','for i in 0..runs {')]:
        edit(path,start,start+mark('prepare','i as i32'))
    f='src/huge/instanced.rs'
    if 'let mut bands_per_group' in (d/f).read_text():
        key='let ms = submit(segment)?;'
        if key in (d/f).read_text():
            edit(f,key,mark('instance {pass} {phase} {first_row} {height} {last} {segment}')+key)
        else:
            key='let measured = autoreleasepool(|_| -> Result<f64> {'
            edit(f,key,mark('instance {pass} {phase} {first_row} {height} {last}')+key)
    f='src/metal_pt.rs'
    key='let timed = serial_tiles.then(|| cb.clone());'
    if key not in (d/f).read_text(): key='let command = cb.clone();\n            if let Some(t) = begin_encoding'
    edit(f,key,mark('wave {s0} {first_row} {rows} {depth} {lanes}')+key)
    key='let (cb, n) = gpu.check(g, &params, &acc_c, &acc_a, &acc_n, attempt)?;'
    if key in (d/f).read_text():
        s=(d/f).read_text()
        (d/f).write_text(s.replace(key,mark('check')+key))
    key='params.sample_group = first;'
    edit(f,key,mark('fused {s0} {first} {rows}')+key)
    key='for tile in guide_tiles(params.width, params.height, pass.limit) {'
    (d/f).write_text((d/f).read_text().replace(key,key+mark('guide')))
    key='passes.before_commit();\n        if clock {'
    edit(f,key,mark('post')+key)
    f='src/oidn.rs'
    key='let dbg = neoblender_ir::envvar::var("OIDN_DEBUG").is_ok();'
    s=(d/f).read_text().replace(key,mark('oidn-io')+key)
    (d/f).write_text(s)
    key='for &f in filters {\n            (api.oidnExecuteFilter)(f);'
    edit(f,key,'for (stage,&f) in filters.iter().enumerate() {\n '+mark('oidn {stage}')+'(api.oidnExecuteFilter)(f);')
    key='(api.oidnReadBuffer)(plan.output'
    edit(f,key,mark('readback')+key)

if __name__ == '__main__':
    instrument(sys.argv[1])

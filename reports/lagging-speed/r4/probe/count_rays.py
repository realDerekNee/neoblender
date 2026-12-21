"""Instrument an isolated copy only. Run after the R3 instrument script with a dense opaque still."""
from pathlib import Path
import sys
root=Path(sys.argv[1])/'crates/neoblender-render/src'
host=root/'metal_pt.rs'
metal=root/'metal_pt.metal'
t=host.read_text()
s=metal.read_text()
mark='''        } else {
            buf_with(dev, &[0u32; 24]).ok_or("still controls")?
        };
        // Caustic map headers'''
assert t.count(mark)==1
t=t.replace(mark,mark.replace('24]', '26]'))
mark='    meter::finish()?;'
assert t.count(mark)==1
t=t.replace(mark,mark+'''
    // Two dedicated words between dispatch state [0,20) and fault counters [22,26).
    if controls.length() != 26*4 || offset != 22*4 || !use_wf || spp != 80
        || npx != 1280*720 || controls.storageMode() != MTLStorageMode::Shared {
        return Err("unexpected layout for diagnostic ray counts".into());
    }
    let ns = unsafe { std::slice::from_raw_parts(controls.contents().as_ptr().cast::<u32>().add(20),2) };
    eprintln!("LAB rays main={} shadow={}",ns[0],ns[1]);''')
t=t.replace('[("c.bin",&acc_c),("a.bin",&acc_a),("n.bin",&acc_n),("h.bin",&ad.half_sum)]','[("a.bin",&acc_a)]')
t=t.replace('if let Some(ad)=&adaptive_gpu {','if adaptive_gpu.is_some() {',1) if t.count('if let Some(ad)=&adaptive_gpu {')==1 else t
mark='''    uint n_act = atomic_load_explicit(&ctrl[2], memory_order_relaxed);
    bool need_exact = false;'''
assert s.count(mark)==1
s=s.replace(mark,mark.replace('    bool need_exact = false;', '''    if (tid == 0u && (P.packed_refine >> 2) == 22u)
        atomic_fetch_add_explicit(ctrl + 20, n_act, memory_order_relaxed);
    bool need_exact = false;'''))
k=s.index('kernel void wf_shadow(')
mark='    if (tid >= atomic_load_explicit(&ctrl[1], memory_order_relaxed)) return;'
assert mark in s[k:]
s=s[:k]+s[k:].replace(mark,mark+'''
    if (tid == 0u && (P.packed_refine >> 2) == 22u)
        atomic_fetch_add_explicit(ctrl + 21, atomic_load_explicit(ctrl + 1, memory_order_relaxed), memory_order_relaxed);''',1)
host.write_text(t)
metal.write_text(s)

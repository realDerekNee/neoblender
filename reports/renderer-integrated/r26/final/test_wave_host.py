"""CPU-only checks for the compiled host loop with mock Metal commands.

Run from the extracted kit root with rustc on PATH. The scheduler, counter
ownership, fault checks and drain are the actual Rust source. Encoding,
device waits and Metal allocations are simulated. No GPU timings are made.
"""
import subprocess as sp
from pathlib import Path
import tempfile

src = Path('crates/neoblender-render/src').resolve()
full = (src/'huge/instanced.rs').read_text()
def part(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]

fence = part(full, 'let metal_commands = ', 'let mut intervals = vec![];')
fence = fence.replace('ProtocolObject<dyn MTLCommandBuffer>', 'Buffer')
loop = part(full, 'let mut counts_by_depth = ', 'bands_per_group.push(bands);')
loop = loop[:loop.rindex('if wave && !split && !profile {')]
assert 'enc.setBuffer_offset_atIndex(Some(&faults[slot]), 0, 28)' in loop
assert 'enc.setBuffer_offset_atIndex(Some(&active[slot]), 0, 19)' in loop
loop = loop.replace('Obj<dyn MTLCommandBuffer>', 'Buffer')
# The stand-in sets distinct counts in each slot and trips the fault
# before retiring the previous band, to detect cross-band contamination.
encode = part(loop, 'let mut submit = |segment:', 'let mut measured = 0.;')
submission = part(encode, 'if overlap {', 'if split {')
loop = loop.replace(encode, '''
    let submit = |_segment:u32| -> Result<(Option<Buffer>, f64)> {
        assert!(sequence <= 2048);
        assert_eq!(slot, if overlap { (sequence-1)%2 } else { 0 });
        let cb = Buffer{ next:&next, current:&current, position:sequence, slot,
                         pending:&pending, last, fail, high: &high };
        unsafe {
            let p=continuations.as_ref().unwrap().0[slot].contents().as_ptr();
            assert_eq!(*p.add(1), 0);
            *p.add(1) = pixels;
            if fail=="counts" && last { *p.add(stages)=1; }
            if fail=="guard" && sequence==2 { *faults[slot].contents().as_ptr()=9; }
        }
        let subtotal=0.;
''' + submission + '''
        Ok((None, subtotal+ms))
    };
''')
loop = loop.replace('Option<Buffer>', "Option<Buffer<'_>>")
bands = (src/'huge/instanced/bands.rs').read_text()
prefix = r"""
#![allow(dead_code,unused_variables,unused_mut,unused_assignments)]
use std::cell::{Cell, UnsafeCell};
use std::ptr::NonNull;
type Result<T>=std::result::Result<T,String>;
struct Memory(UnsafeCell<[u32;1024]>);
impl Memory {
    fn new()->Self { Self(UnsafeCell::new([0;1024])) }
    fn contents(&self)->NonNull<u32> { NonNull::new(self.0.get().cast::<u32>()).unwrap() }
}
struct Buffer<'a> {
    next:&'a Cell<usize>, current:&'a Cell<usize>, position:usize, slot:usize,
    pending:&'a [Cell<bool>;2], last:bool, fail:&'a str, high:&'a Cell<usize>,
}
impl Buffer<'_> {
    fn commit(&self) {
        assert_eq!(self.next.get()+1,self.position);
        assert!(!self.pending[self.slot].replace(true));
        self.next.set(self.position);
        self.high.set(self.high.get().max(self.position-self.current.get()));
    }
}
fn completed_times(cb:&Buffer)->Result<[f64;2]> {
    assert_eq!(cb.current.get()+1,cb.position);
    assert!(cb.pending[cb.slot].replace(false));
    cb.current.set(cb.position);
    if cb.fail=="device" && cb.last { return Err("device".into()) }
    let ms=if cb.last { if cb.fail=="invalid" {0.} else {125.} } else { 3. };
    Ok([1.,1.+ms*0.001])
}
mod render {
use super::*;
mod bands { __FIT__ }
pub fn exercise(h:u32, sparse:bool, variant:&str, fail:&str)->Result<()> {
    let (i,pass,mode)=(0,0,0);
    let (w,group,stages,bands_per_row)=(1024u32,1u32,3usize,1u32);
    let (wave,deferred,split,profile,debug_interval)=(true,variant=="deferred",variant=="split",variant=="profile",variant=="interval");
    let active_widths=(0..h).map(|i| if i%4==0 {0} else {w}).collect::<Vec<_>>();
    let rows=if profile { h } else { 12 };
    let mut camera=crate::metal_budget::Bands::camera(h,w,true,variant=="heavy",false);
    let mut visibility=crate::metal_budget::Bands::new(h,w,false,false,true);
    let next=Cell::new(0); let current=Cell::new(0); let high=Cell::new(0);
    let pending=[Cell::new(false),Cell::new(false)];
    let faults=[Memory::new(),Memory::new()];
    let continuations=Some(([Memory::new(), Memory::new()],));
    let walks:Option<(u8,Memory)>=None;
    let replay:Option<(u8,Memory,u8)>=None;
    let output_size=0;
    let (mut counts,mut longest)=([0u64;4],[0u32;4]);
    let (mut submissions,mut submission_ms,mut rows_per_band)=(vec![],vec![],vec![]);
    let (mut busy,mut shadow,mut probes)=(0.,0.,vec![]);
    let diagnostics=|| {};
    __FENCE__
    __LOOP__
    assert_eq!(next.get(),current.get());
    assert!(!pending.iter().any(|p|p.get()));
    let (num,peak,valid)=metal_commands.get();
    assert_eq!(num as usize,next.get());
    assert_eq!(valid,fail!="invalid");
    if valid { assert_eq!(peak,125.); }
    let pipeline=matches!(variant,"heavy"|"normal");
    assert_eq!(high.get(),if pipeline { current.get().min(2) } else { 1 });
    if !split && !profile {
        assert_eq!(submissions.len(),current.get());
        let mut y=[0,0];
        for (_,_,phase,offset,height,_,_) in submissions {
            assert_eq!(y[phase],offset); y[phase]+=height;
        }
        assert_eq!(y,[h, if deferred {h} else {0}]);
        let n=if sparse {active_widths.iter().sum()} else {h*w};
        assert_eq!(counts_by_depth[0], n + if deferred {h*w} else {0});
        if valid { assert_eq!(*submission_ms.last().unwrap(),125.); }
    }
    Ok(())
}
}
fn main(){
    let mut cases=0;
    for variant in ["normal","heavy","split","profile","interval","deferred"] {
        for h in [1,12,13,24,25,54,96,1091] {
            for sparse in [false,true] {
                for fail in ["none","invalid","device","counts"] {
                    let r=render::exercise(h,sparse,variant,fail);
                    match fail {
                        "device"=>assert_eq!(r.unwrap_err(),"device"),
                        "counts"=>assert_eq!(r.unwrap_err(),"invalid continuation counts"),
                        _=>r.unwrap(),
                    }
                    cases+=1;
                }
            }
        }
        if variant!="profile" {
            let e=render::exercise(25,false,variant,"guard").unwrap_err();
            assert!(e.contains("guard 0x9") && e.contains("rows 12+12"),"{e}");
            cases+=1;
        }
    }
    println!("{cases} host scheduling, FIFO retirement, timing validity, peak, guard and count checks passed");
}
"""
program = '#[path="'+str(src/'metal_budget.rs')+'"] mod metal_budget;\n'
program = prefix.replace('use std::cell::',program+'use std::cell::',1).replace(
    '__FIT__',part(bands,'pub(super) fn fit','#[cfg(test)]')).replace('__FENCE__',fence).replace('__LOOP__',loop)
with tempfile.TemporaryDirectory() as root:
    binary = Path(root)/'host'
    sp.run(['rustc','--edition','2021','--cfg','feature="huge-scenes"','-','-o',binary],
           input=program, text=True, check=True)
    sp.run([binary],check=True)

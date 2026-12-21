from pathlib import Path
import sys
p=Path(sys.argv[1])/'crates/neoblender-render/src/metal_pt.rs'
s=p.read_text()
def fix(old,new):
    global s
    assert s.count(old)==1,old
    s=s.replace(old,new)
fix('    let compact = (core || track_emitters || sparse || reserve>0)', '''    let thin = if reserve>0 && reserve*4<spp && adaptive.is_some_and(|a|a.is_check(4*reserve))
        && neoblender_ir::envvar::var("STILL_THIN").as_deref()==Ok("1") {4*reserve} else {0};
    let compact = (core || track_emitters || sparse || reserve>0)''')
fix('let samples = if track_emitters || reserve>0 {','let samples = if track_emitters || reserve>0 && s0<reserve {')
fix('                if sparse {\n                    // Repack','''                if reserve>0 {
                    let groups=(1_048_576 / live.max(1) / film_batch as usize).clamp(1,4) as u32;
                    packed_samples.min(groups * film_batch)
                } else if sparse {
                    // Repack''')
fix('let mut until = if reserve>0 && s0>=reserve {spp} else {next_stop(s0)};', 'let mut until = if reserve>0 && s0>=reserve { if s0<thin{thin}else{spp} } else {next_stop(s0)};')
fix('reserve==0 || s0<=reserve','reserve==0 || s0<=reserve || s0==thin')
p.write_text(s)

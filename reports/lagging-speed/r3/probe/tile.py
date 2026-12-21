"""Change only the fused textured grid. Do not change sample count, sample order, PSOs, bindings or source."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'crates/neoblender-render/src/metal_pt.rs'
s=p.read_text()
a='        let (tg_w, tg_h) = (8usize, 8usize);'
assert s.count(a)==1
s=s.replace(a,'''        let (tg_w, tg_h) = if !core && textured && !nodes && !has_volume && !raster
            && adaptive.is_none() && progress.stride == 0 && !attempt.recovering()
            && tew == 32 && pso.maxTotalThreadsPerThreadgroup() >= 128
        {
            match neoblender_ir::envvar::var("STILL_TILE").as_deref() {
                Ok("8x4") => (8,4),
                Ok("4x8") => (4,8),
                Ok("8x16") => (8,16),
                _ => (8,8),
            }
        } else {
            (8,8)
        };
        if dbg {
            eprintln!("lab: fused tile {tg_w}x{tg_h} di={di}");
        }''')
p.write_text(s)

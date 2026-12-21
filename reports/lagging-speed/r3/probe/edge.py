from pathlib import Path
import sys
S=Path(sys.argv[1])/'crates/neoblender-render/src'
p=S/'metal_still.rs'
p.write_text(p.read_text()+'\n'+Path('edge.rs').read_text())
p=S/'metal_pt.rs'
s=p.read_text().replace('&& neoblender_ir::envvar::var("STILL_GLASS_DETAIL").as_deref() == Ok("1")','&& matches!(neoblender_ir::envvar::var("STILL_GLASS_DETAIL").as_deref(), Ok("1" | "edge"))')
p.write_text(s)
p=S/'pathtracer.rs'
s=p.read_text().replace('        crate::metal_still::glass_detail(w as usize, &color, &variance, &mut final_hdr);','''        if neoblender_ir::envvar::var("STILL_GLASS_DETAIL").as_deref() == Ok("edge") {
            crate::metal_still::edge_detail(w as usize, &color, &variance, &mut final_hdr);
        } else {
            crate::metal_still::glass_detail(w as usize, &color, &variance, &mut final_hdr);
        }''')
p.write_text(s)

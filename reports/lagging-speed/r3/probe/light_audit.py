"""Apply to an instrumented scratch copy only. Dense ordinary wavefront, no path or PDF modifications."""
from pathlib import Path
import sys
root=Path(sys.argv[1])/'crates/neoblender-render/src'
f=root/'metal_pt.rs'
rs=f.read_text()
before='''            buf_with(dev, &[0u32; 24]).ok_or("still controls")?
        };
        // Caustic map'''
after='''            if compact || npx > 512*1024 || !has_transmission || film_npx!=npx || spp>320 {
                return Err("unapproved counter geometry".into());
            }
            buf_with(dev, &vec![0u32; 24 + 12*npx]).ok_or("still controls")?
        };
        // Caustic map'''
assert before in rs
rs=rs.replace(before,after).replace('let root=std::path::PathBuf::from(root);','''let root=std::path::PathBuf::from(root);
        if controls.length()!=(24+npx*12)*4 || controls.storageMode()!=MTLStorageMode::Shared {return Err("wrong audit buffer".into());}
        let data=unsafe {std::slice::from_raw_parts(controls.contents().as_ptr().cast::<u8>().add(80), npx*12*4)};
        std::fs::write(root.join("light.bin"), data).map_err(|e|e.to_string())?;''')
f.write_text(rs)
f=root/'metal_pt.metal'
s=f.read_text()
k='kernel void wf_shade('
s=s.replace(k,'''inline void lab_add(constant Params &P, device atomic_uint *ctrl, uint px, uint col, float amount) {
    uint n=P.width*P.height;
    if((P.packed_refine>>2u)!=20u+12u*n || px>=n || col>=12u || !isfinite(amount) || amount<=0.f) return;
    atomic_fetch_add_explicit(ctrl+20u+px*12u+col,uint(round(min(amount,100.f)*8192.f)),memory_order_relaxed);
}
'''+k,1)
start=s.index(k)
sub=s[start:]
k='add_clamped(P, L_add, clt, int(bounce) - 1);'
assert sub.count(k)==1
sub=sub.replace(k,'''float3 actual=add_clamped(P, L_add, clt, int(bounce) - 1);
                    float y_event=dot(actual,float3(.2126f,.7152f,.0722f));
                    lab_add(P,ctrl,pixel_idx,n_diff?2u:n_trans?1u:0u,y_event);
                    lab_add(P,ctrl,pixel_idx,li==0u?3u:4u,y_event);
                    lab_add(P,ctrl,pixel_idx,5u,1.f);
                    lab_add(P,ctrl,pixel_idx,6u,w);
                    lab_add(P,ctrl,pixel_idx,7u,y_event*y_event);
                    if (w>.999f) lab_add(P,ctrl,pixel_idx,8u,y_event);''')
k='if (FC_HAS_VOLUME) {\n                // Only one primary volume shadow'
assert k in sub
sub=sub.replace(k,'''float y_shadow=dot(cc,float3(.2126f,.7152f,.0722f));
            lab_add(P,ctrl,pid%(P.width*P.height),9u,y_shadow);
            lab_add(P,ctrl,pid%(P.width*P.height),10u,y_shadow*y_shadow);
            lab_add(P,ctrl,pid%(P.width*P.height),11u,1.f);
            '''+k,1)
f.write_text(s[:start]+sub)

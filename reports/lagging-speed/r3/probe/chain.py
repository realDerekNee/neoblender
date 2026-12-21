"""Scratch experiment. Share a conditional sample only between pure glass Fresnel draws."""
from pathlib import Path
import sys
S=Path(sys.argv[1])/'crates/neoblender-render/src'
p=S/'metal_pt.metal'
s=p.read_text()
begin='inline bool sample_closure('
signature=next(t for t in s.splitlines() if t.startswith(begin))
assert signature.endswith(') {')
s=s.replace(signature,'''#ifdef NB_PACKED_LOBES
'''+signature[:-3]+''', thread float *tail = nullptr) {
#else
'''+signature+'''
#endif''',1)
def fix(text,after):
    global s
    assert s.count(text)==1,(text,s.count(text))
    s=s.replace(text,after)
for pat in ['            float pr = fc.x / max(fc.x + avg3(tr), 1.e-12f);','            float pr = refl / max(refl + tr, 1e-12f);']:
    i=s.index(pat,s.index(begin))
    s=s[:i]+s[i:].replace(pat,pat+'''
#ifdef NB_PACKED_LOBES
            // Invert on the chosen interval. Endpoint masses are either
            // deterministic or impossible, leaving the same uniform sample.
            if (tail != nullptr) {
                float r = u.w;
                if (pr > 0.f && pr < 1.f)
                    r = u.w < pr ? u.w / pr : (u.w - pr) / (1.f - pr);
                *tail = clamp(r, 0.f, 0.99999994f);
            }
#endif''',1)
pat='        bool chain = (P.guide_mode & 0x20u) != 0u;'
fix(pat,pat+'''
#ifdef NB_PACKED_LOBES
        bool stratify = (P.replay_stride_minus_one & 16u) != 0u;
        chain = chain || stratify;
#endif''')
pat='            } else if (!sample_closure(c, cl, wi, u_bsdf, p, P.glass_guide, wo, f, pdf, label)) break;'
fix(pat,'''#ifdef NB_PACKED_LOBES
            } else if (stratify && cl.n == 1u && cl.lobes[0].kind == K_GLASS && bounce < 5u) {
                if (!camera_ray && wr.d_len.w >= 0.f) u_bsdf.w = wr.d_len.w;
                if (!sample_closure(c, cl, wi, u_bsdf, p, P.glass_guide, wo, f, pdf, label, &carry)) break;
#endif
'''+pat)
p.write_text(s)
p=S/'metal_pt.rs'
s=p.read_text()
pat='            if reserve > 0 {\n                if lobe_limit==0'
fix(pat,'''            if lobe_limit != 0 && !has_transparent && !has_volume && !walk && !ctx.delta_glass
                && (params.guide_mode & !0x1800) == 0 && params.flight_guide == 0
                && params.replay_stride_minus_one == 0 && !ctx.sharp_caustics
                && neoblender_ir::envvar::var("STILL_STRATIFY").as_deref()==Ok("1") {
                params.replay_stride_minus_one = 16;
                if dbg {eprintln!("nb: stratified Fresnel paths");}
            }
'''+pat)
fix('params.replay_stride_minus_one = (reserve<<8)','params.replay_stride_minus_one |= (reserve<<8)')
p.write_text(s)

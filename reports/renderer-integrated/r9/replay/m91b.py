from h9 import *
r=Path('crates/neoblender-render/src')
def splice(a,b):
 return a[:a.index('    let adaptive = adaptive.or_else')]+b[:b.index('        prefix?;')].replace('&& use_wf','&& use_wf && !caustic && !studio_scene')+a[a.index('        if !caustic'):]
def join_closure(a,b):
 return b[:b.index('inline Closure')]+a[:a.index('#if NB_RECIPROCAL')]+b[b.index('#if NB_CURVES',b.index('inline Closure')):b.index('#if NB_REF')]+'#if NB_RECIPROCAL\n'
sol={
 'metal_still.rs':[lambda a,b:a+'    }\n}\n\n'+b,lambda a,b:a+'}\n\n#[test]\n'+b],
 'metal_pt.rs':[
 lambda a,b:a.replace(r'\n{SRC}',r'\n#define NB_MATERIALS {}\n#define NB_CURVES {}\n{SRC}'),splice,
 lambda a,b:a.replace('|| adaptive.is_some_and', '|| first.is_some_and(|n| done >= n && matches!(done, 4 | 8)) || adaptive.is_some_and'),
 lambda a,b:a+b[b.index('    let hdr_guide'):b.index('    let (controls, offset)')].replace('params.guide_mode |= 0x80; // HDR_PATH_GUIDE, low byte reserved for still AOV selection','params.replay_stride_minus_one = 1; // HDR guide bit on the wavefront still path only.'),
 'a',lambda a,b:a+'        }\n'+b],
 'pathtracer.rs':[lambda a,b:a+'}\n\n'+b,lambda a,b:a.replace('win.h == win.film_h,\n','win.h == win.film_h,\n                        neoblender_ir::envvar::var("CORE_LOW_AUX").as_deref() == Ok("1"),\n')],
 'metal_pt.metal':[lambda a,b:b.replace('#if NB_REF','#if NB_RECIPROCAL'),join_closure,lambda a,b:b.replace('NB_REF ?', 'NB_RECIPROCAL ?'),lambda a,b:b.replace('NB_REF ?', 'NB_RECIPROCAL ?'),'a','a','a','a',lambda a,b:a+b[b.index('constant uint HDR_PATH_GUIDE'):b.index('constant uint SORT_OPAQUE')].replace('HDR_PATH_GUIDE = 0x80u','HDR_PATH_GUIDE = 1u').replace('P.guide_mode & HDR_PATH_GUIDE','P.replay_stride_minus_one & HDR_PATH_GUIDE'),'a','a','a','a']
}
for f in sol:
 p=r/('pathtracer/'+f if f=='coat.rs' else f)
 p.write_bytes((Path('.integrate/tmp9-1')/(f+'.2')).read_bytes())
 resolve([p],sol,None)
p=r/'metal_pt.metal'
h=sp.check_output(['git','show','HEAD:'+str(p)],text=True)
v=p.read_text()
def restore(begin,end,after):
 global v
 a=v.index(begin,v.index(after));b=v.index(end,a)
 i=h.index(begin,h.index(after));j=h.index(end,i)
 v=v[:a]+h[i:j]+v[b:]
restore('    // A zero-width lobe','    float correction = 1.f;', 'inline bool sample_closure(')
v=v[:v.index('#if NB_REF\n// Shared discrete split')]+v[v.index('inline bool sample_closure('):]
restore('            Aov aov; aov.weighted=false;', '            mis_pdf = ', 'kernel void wf_shade(')
v=v.replace('half4(half3(aov_tp * min(aov.diff_alb + cl.emission, float3(4.0f))), 0.0h)','wf_path_guide(P, aov_tp, aov.diff_alb + cl.emission)')
v=v.replace('gid.y += P.group_count;', 'gid.y += P.replay_offset;').replace('This pipeline never accumulates light groups. Reuse the group-count','Wavefront stills do not replay animation. Reuse the replay offset')
v=v.replace('uint offset = m.flags >> 2;', 'uint offset = (m.flags == 0x80000000u) ? uint(m.pa) : 0u;')
p.write_text(v)
p=r/'metal_pt.rs';v=p.read_text().replace('params.pad_g[1] = next_row as u32;', 'params.replay_offset = next_row as u32;').replace('params.pad_g[1] = 0;\n            next_row', 'params.replay_offset = 0;\n            next_row')
v=v.replace('data[i].flags = (offset as u32) << 2;','data[i].flags = 1 << 31;\n        data[i].pa = offset as f32;').replace('(data[i].flags >> 2) as usize','data[i].pa as usize').replace('Flags[31:2] store a relative','Only flag 31 designates pa as a relative')
start=v.index('                let gx = (w as usize).div_ceil(8);',v.index('// 2. wf_raygen'))
end=v.index('            }\n            // 3. Wavefront',start)
other=(Path('.integrate/tmp9-1/metal_pt.rs.2')).read_text()
t=other.index('            let gx = (w as usize).div_ceil(8);',other.index('            // 1. wf_init',other.index('let mut tile_count')))
v=v[:start]+''.join('    '+l for l in other[t:other.index('>>>>>>>',t)].splitlines(True))+v[end:]
p.write_text(v)

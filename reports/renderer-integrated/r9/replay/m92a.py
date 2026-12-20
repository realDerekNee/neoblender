from h9 import *
r=Path('crates/neoblender-render/src')
def alpha(a,b): return a.replace('(2u|8192u|131072u)))','(2u|8192u|131072u)) || mat_hidden(m) != 0u)')
def legacy(a,b):return a.replace('if (FC_FIXED_LOBES) {','if (FC_FIXED_LOBES && hidden == 0u) {').replace('i < c.n; i++','i < (FC_FIXED_LOBES ? MAX_LOBES : c.n); i++')+'        if (c.lobes[i].sw <= 0.f || (lobe_ray(c.lobes[i].kind, geo_trans) & hidden) != 0u) continue;\n'
sol={
'pathtracer.rs':[lambda a,b:a.replace('glossy: true,','glossy,\n                    hidden,'),lambda a,b:a+'            hidden: m.m.ray_hidden,\n',lambda a,b:b[:b.index('    // Previous')]+a,lambda a,b:a[:a.index('        // Alpha')]+b],
'metal_pt.rs':['a',lambda a,b:a.replace('|| mi.transparency','|| mi.m.ray_hidden != 0\n                    || mi.transparency')],
'metal_pt.metal':[
 lambda a,b:a.replace('diffuse_share=nullptr','diffuse_share=nullptr, uint hidden=0u'),legacy,lambda a,b:a.replace('uint group; uint emitter;','uint group; uint emitter; uint hidden;'),'ab',
 lambda a,b:a.replace('        return true;','        out.hidden = mat_hidden(c.mats[c.tris[ml.tri].mat]);\n        return true;').replace('LightG l = c.lights[idx];','LightG l = c.lights[idx];\n    out.hidden = l.group >> 24u;'),alpha,lambda a,b:a+'    uint rtype;\n',lambda a,b:a.replace('st.camera_ray = true;', 'st.rtype = RV_CAMERA;\n    st.camera_ray = true;'),lambda a,b:a+'                if ((l.group >> 24u) & st.rtype) continue;\n',lambda a,b:a+'            if (mat_hidden(m) & st.rtype) transparency = 1.f;\n','a',alpha,lambda a,b:a.replace('(1u << 26));','(1u << 26) | (RV_CAMERA << 27));'),'                    if ((l.group >> 24u) & rtype) continue;\n',alpha]}
for f in sol:resolve([r/f],sol,None)
p=r/'metal_pt.rs';v=p.read_text()
v=v.replace('g._pad[1] = l.hidden;', 'g.group = (l.hidden & 31) << 24;').replace('Shader '+chr(96)+'pad1'+chr(96),'Upper group byte').replace('light.group = id;', 'light.group = (light.group & 0xff00_0000) | id;')
v=v.replace('as u32) << 1),\n    }\n}\n\nfn light_g', 'as u32) << 1)\n            | ((m.ray_hidden & 31) << 24),\n    }\n}\n\nfn light_g')
assert 'm.ray_hidden & 31' in v
p.write_text(v)
p=r/'metal_pt.metal'; v=p.read_text()
v=v.replace('m.flags >> 2u','m.flags >> 24u').replace('MatG.flags bits 2-6','MatG.flags bits 24-28').replace("a light's pad1","a light's high group byte")
v=v.replace('c.lights[idx].group);','(c.lights[idx].group & 0xffffffu));').replace('accumulate(c, l.group,','accumulate(c, l.group & 0xffffffu,')
v=v.replace('if (FC_FIXED_LOBES && !diffuse_share)', 'if (FC_FIXED_LOBES && !diffuse_share && !hidden)')
v=v.replace('inline float4 eval_closure(thread const Closure &c, float3 wi, float3 wo) { return eval_closure(c, wi, wo, 0u); }\n','')
v=v.replace('? &diffuse : nullptr);','? &diffuse : nullptr, ls.hidden);').replace('eval_closure(cl, wi, ls.dir, ls.hidden)','eval_closure(cl, wi, ls.dir, 0xffffffffu, nullptr, ls.hidden)')
p.write_text(v)

from edit18 import *
def host(s):
    s=rep(s,'    let generator = pipeline::Generator {\n        layer_offset,',r'''    // For a clamped, non-tree distribution the reference density must also
    // be used by the inverse MIS leg. Keep masked and volume proposals intact.
    let flat_nee = !reference && !spec.light_tree && spec.environment.is_none()
        && !spec.lamps.is_empty() && !shadows.scattering
        && spec.lamps.iter().all(|l| l[4][3] as u32 & 14 == 14)
        && (effective[2][0] > 0. || effective[2][1] > 0.);
    let lamp_mass = if features.emitter { 0.5f32 } else { 1.0f32 };
    let debug = if flat_nee {
        format!("{debug}#define NB_FLAT_LAMP_MASS {lamp_mass:.1}f\n")
    } else { debug };
    let generator = pipeline::Generator {
        layer_offset,''')
    return rep(s,'    report["deferred"] = json!(deferred);','''    report["deferred"] = json!(deferred);
    report["flat_analytic_mass"] = json!(if flat_nee { lamp_mass } else { 0. });''')
def lamp(s):
    s=rep(s,'float dist,misPdf,total,referencePdf;', 'float dist,misPdf,total,referencePdf,ratio;')
    s=rep(s,'    SampledLamp v={};','    SampledLamp v={};\n    v.ratio=1.f;')
    s=rep(s,'        if(reference_lamp(v.shadow,spatialMis,v.mask))','''#ifdef NB_FLAT_LAMP_MASS
        // (p/q)*clip(f/p,L) = clip(f/q,L*p/q); never clip f/q at L.
        if(surface)v.ratio=NB_FLAT_LAMP_MASS*total/(float(count)*a);
#endif
        if(reference_lamp(v.shadow,spatialMis,v.mask))''')
    s=rep(s,'float end,uint mask,float pdf,bool spatialMis,uint receiver){','float end,uint mask,float pdf,bool spatialMis,uint receiver,bool clamped){')
    s=rep(s,'        float weight=pdf==0.f?1.f:pair_balance(pdf,other);','''#ifdef NB_FLAT_LAMP_MASS
        if(clamped)other=NB_FLAT_LAMP_MASS/(float(count)*area*jac);
#endif
        float weight=pdf==0.f?1.f:pair_balance(pdf,other);''')
    s=rep(s,'previousPdf,previousSpatialMis,receiver),hitLimit);','previousPdf,previousSpatialMis,receiver,hitLimit>0.f),hitLimit);')
    s=rep(s,'pair_balance(light.misPdf,eval.w*(1.f-prob))','pair_balance(light.misPdf*(limit>0.f?light.ratio:1.f),eval.w*(1.f-prob))')
    s=rep(s,'direct*visibility(as,b,p,ng,light,window,medium,info.transparent),limit);','direct*visibility(as,b,p,ng,light,window,medium,info.transparent),limit*light.ratio);')
    s=rep(s,'            float w=pair_balance(lamp.misPdf,eval.w);','''            float directLimit=limit*lamp.ratio;
            float w=pair_balance(lamp.misPdf*(limit>0.f?lamp.ratio:1.f),eval.w);''')
    s=rep(s,'packed_float3(lamp.dir),limit,packed_float3(tp*bsdf*lamp.le)','packed_float3(lamp.dir),directLimit,packed_float3(tp*bsdf*lamp.le)')
    s=rep(s,'L+=clipped(tp*bsdf*lamp.le,limit);','L+=clipped(tp*bsdf*lamp.le,directLimit);')
    return rep(s,'L+=clipped(energy*vis,limit)/test;','L+=clipped(energy*vis,directLimit)/test;')
g='crates/neoblender-render/src/huge/instanced'
edit('candidate','density',{g+'.rs':host,g+'.metal':lamp})

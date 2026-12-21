from edit18 import *
def exporter(s):
    s=rep(s,'lamps = []','lamps = []\nlamp_curves = []')
    s=rep(s,'        if [a[0] for a in controls["lights"]]','''        if lamp_curves != snapshot.get("lamp_curves", [[0.0] * 4] * len(lamps)):
            raise ValueError("distance falloff changed, full capture required")
        if [a[0] for a in controls["lights"]]''')
    s=rep(s,'def lamp(o, m):','''def distance_source(em):
    """Recognize a clamped scalar distance ramp mixing emission with an empty socket."""
    plain = [0.0] * 4
    if not em or em.type != "MIX_SHADER" or em.mute:
        return em, plain
    first, second = (source(em.inputs[i]) for i in (1, 2))
    if bool(first) == bool(second):
        return em, plain
    ramp = source(em.inputs[0])
    modes = {"LINEAR": 1, "SMOOTHSTEP": 2, "SMOOTHERSTEP": 3}
    if not (ramp and not ramp.mute and ramp.type == "MAP_RANGE" and ramp.data_type == "FLOAT"
            and ramp.interpolation_type in modes and ramp.clamp):
        return em, plain
    for name, value in (("From Min", 0), ("From Max", 1), ("To Min", 0), ("To Max", 1)):
        if ramp.inputs[name].is_linked or ramp.inputs[name].default_value != value:
            return em, plain
    div = source(ramp.inputs[0])
    if not (div and not div.mute and div.type == "MATH" and div.operation == "DIVIDE"
            and not div.inputs[1].is_linked and div.inputs[0].is_linked):
        return em, plain
    link = div.inputs[0].links[0]
    reach = div.inputs[1].default_value
    if (link.from_node.type != "LIGHT_PATH" or link.from_node.mute or link.from_socket.name != "Ray Length"
            or not np.isfinite(reach) or reach <= 0):
        return em, plain
    return first or second, [float(reach), float(modes[ramp.interpolation_type]), float(first is not None), 0.0]


def lamp(o, m):''')
    s=rep(s,'    em = active(light.node_tree, "OUTPUT_LIGHT")','''    em, curve = distance_source(active(light.node_tree, "OUTPUT_LIGHT"))
    if curve[0] and light.type == "SUN":
        raise ValueError("unbounded sun ray distance")''')
    s=rep(s,'        lamps.append(','        lamp_curves.append(curve)\n        lamps.append(')
    s=rep(s,'                    "lamps": lamps,','''                    "lamps": lamps,
                    **({"lamp_curves": lamp_curves} if any(c[0] for c in lamp_curves) else {}),''')
    s=rep(s,'    separate_channels = False','    separate_channels = False\n    curved = False')
    s=rep(s,'            separate_channels |= bool(o.visible_diffuse)','            curved |= bool(distance_source(active(o.data.node_tree, "OUTPUT_LIGHT"))[1][0])\n            separate_channels |= bool(o.visible_diffuse)')
    return rep(s,'            "separate_channels": separate_channels','            "curved": curved,\n            "separate_channels": separate_channels')
def rust(s):
    s=rep(s,'    lamps: Vec<[[f32; 4]; 6]>,','''    lamps: Vec<[[f32; 4]; 6]>,
    #[serde(default)]
    lamp_curves: Vec<[f32; 4]>,''')
    s=rep(s,'            lamps: vec![],','            lamps: vec![],\n            lamp_curves: vec![],')
    s=rep(s,'    let lamps = buf_with(d, &lights).ok_or("lamps")?;', '''    // Preserve the original six-vector stride for graphs with no linked falloff.
    let lamps = if spec.lamp_curves.is_empty() {
        buf_with(d, &lights)
    } else {
        if spec.lamp_curves.len() != nlights as usize {
            return Err("lamp curve count mismatch".into());
        }
        let mut rows = Vec::with_capacity(lights.len() * 7);
        for (light, curve) in lights.iter().zip(&spec.lamp_curves) {
            if !curve.iter().all(|x| x.is_finite()) || curve[0] < 0.
                || (curve[0] > 0. && ![1., 2., 3.].contains(&curve[1]))
                || ![0., 1.].contains(&curve[2])
            {
                return Err("invalid lamp curve".into());
            }
            rows.extend_from_slice(light);
            rows.push(*curve);
        }
        buf_with(d, &rows)
    }.ok_or("lamps")?;''')
    return s
def pipe(s):
    s=rep(s,'    pub pixel_filter: footprint::Filter,','    pub pixel_filter: footprint::Filter,\n    #[serde(default)]\n    pub curved: bool,')
    s=rep(s,'            pixel_filter: spec.pixel_filter,','            pixel_filter: spec.pixel_filter,\n            curved: !spec.lamp_curves.is_empty(),')
    s=rep(s,'            pixel_filter,\n        } = inputs;', '            pixel_filter,\n            curved,\n        } = inputs;')
    s=rep(s,'        let reference = crate::pathtracer::physics_reference();','''        if curved {
            debug.push_str("#define NB_LAMP_RAMP 1\\n");
        }
        let reference = crate::pathtracer::physics_reference();''')
    s=rep(s,'let debug = format!("{debug}#define NB_NODE_QUERIES', 'let mut debug = format!("{debug}#define NB_NODE_QUERIES')
    import re
    return re.sub(r'(?m)^( +)pixel_filter: Default::default\(\),',r'\1curved: false,\n\g<0>',s)
def msl(s):
    s=rep(s,'struct LampData{float4 center,x,y,z,power,weights;};','''#if NB_LAMP_RAMP
struct LampData{float4 center,x,y,z,power,weights,ramp;};
inline float ray_falloff(float4 ramp,float distance){
    if(ramp.x==0.f)return 1.f;
    float u=saturate(distance/ramp.x);
    if(ramp.y==3.f)u=u*u*u*(10.f+u*(6.f*u-15.f));
    else if(ramp.y==2.f)u=u*u*(3.f-2.f*u);
    return saturate(ramp.z>0.f?1.f-u:u);
}
#else
struct LampData{float4 center,x,y,z,power,weights;};
#endif''')
    s=rep(s,'            v.dist=length(delta);v.dir=delta/max(1.e-9f,v.dist);','''            v.dist=length(delta);v.dir=delta/max(1.e-9f,v.dist);
#if NB_LAMP_RAMP
            v.le*=ray_falloff(l.ramp,v.dist);
#endif''')
    return rep(s,'            jac=cosine/(t*t);','''            jac=cosine/(t*t);
#if NB_LAMP_RAMP
            scale*=ray_falloff(l.ramp,t);
#endif''')
g='crates/neoblender-render/src/huge/instanced'
edit('displacement','falloff',{'bench/huge/instanced.py':exporter,g+'.rs':rust,g+'/pipeline.rs':pipe,g+'.metal':msl})

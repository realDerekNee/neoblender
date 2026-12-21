from edit18 import *
def host(s):
    s=rep(s,'def lamp(o, m):','''def emission_law(light):
    em, curve = distance_source(active(light.node_tree, "OUTPUT_LIGHT"))
    strength = 1.0
    if em:
        if em.type != "EMISSION" or em.mute:
            raise ValueError("unsupported light closure " + light.name)
        socket = em.inputs[1]
        law = source(socket)
        if law is None:
            strength = socket.default_value
        elif (law.type == "LIGHT_FALLOFF" and not law.mute and socket.links[0].from_socket.name == "Quadratic"
              and not any(law.inputs[k].is_linked for k in ("Strength", "Smooth"))):
            strength = law.inputs["Strength"].default_value
            curve[3] = max(0.0, law.inputs["Smooth"].default_value)
        else:
            raise ValueError("unsupported light strength " + light.name)
    return em, curve, strength


def lamp(o, m):''')
    s=rep(s,'    light = o.data\n    em, curve = distance_source(active(light.node_tree, "OUTPUT_LIGHT"))','    light = o.data\n    em, curve, strength = emission_law(light)')
    s=rep(s,'''        if em.type != "EMISSION" or em.inputs[1].is_linked:
            raise ValueError("linked light " + o.name)
        rgb *= np.array(color(em.inputs[0])) * em.inputs[1].default_value''','''        rgb *= np.array(color(em.inputs[0])) * strength''')
    s=rep(s,'any(c[0] for c in lamp_curves)','any(c[0] or c[3] for c in lamp_curves)')
    return rep(s,'            curved |= bool(distance_source(active(o.data.node_tree, "OUTPUT_LIGHT"))[1][0])','''            _, curve, _ = emission_law(o.data)
            curved |= bool(curve[0] or curve[3])''')
def gpu(s):
    s=rep(s,'    if(ramp.x==0.f)return 1.f;', '''    float r2=distance*distance;
    float smoothWeight=ramp.w>0.f?r2/(r2+ramp.w):1.f;
    if(ramp.x==0.f)return smoothWeight;''')
    return rep(s,'    return saturate(ramp.z>0.f?1.f-u:u);','    return smoothWeight*saturate(ramp.z>0.f?1.f-u:u);')
def rs(s):
    return rep(s,'|| curve[0] < 0.', '|| curve[0] < 0. || curve[3] < 0.')
g='crates/neoblender-render/src/huge/instanced'
edit('daylight','quadratic',{'bench/huge/instanced.py':host,g+'.rs':rs,g+'.metal':gpu})

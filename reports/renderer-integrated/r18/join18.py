from edit18 import *
from inherited18 import port
port('safeHard','hardBox',r/'series/box.patch')
port('hardBox','hardSky',r/'series/daylight.patch')
def host(s):
    s=rep(s,'any(row[1] for row in lamp_ranges)','any(row[1] or row[0] < 0. for row in lamp_ranges)')
    return rep(s,'''        if em.type != "EMISSION" or em.inputs[1].is_linked:
            raise ValueError("linked light " + o.name)
        rgb *= np.array(color(em.inputs[0])) * em.inputs[1].default_value''','''        if em.type != "EMISSION" or em.mute:
            raise ValueError("unsupported light " + o.name)
        socket = em.inputs[1]
        strength = socket.default_value
        if socket.is_linked:
            source = socket.links[0].from_socket
            law = source.node
            if (law.type != "LIGHT_FALLOFF" or law.mute or source.name != "Quadratic"
                    or profile[1] or any(law.inputs[k].is_linked for k in ("Strength", "Smooth"))):
                raise ValueError("unsupported light strength " + o.name)
            # Native point/area sampling already includes inverse square.
            # Zero slope reserves the offset for the negative softening term.
            strength = law.inputs["Strength"].default_value
            profile[0] = -max(0.0, law.inputs["Smooth"].default_value)
        rgb *= np.array(color(em.inputs[0])) * strength''')
def metal(s):
    return rep(s,'    if(m.y==0.f)return 1.f;', '''    if(m.y==0.f){
        float d2=distance*distance;
        return m.x<0.f?d2/(d2-m.x):1.f;
    }''')
g='crates/neoblender-render/src/huge/instanced'
edit('hardSky','hardQuad',{'bench/huge/instanced.py':host,g+'.metal':metal})
port('hardQuad','hardCache',r.parent/'r17/cache-layout-test.patch')
port('hardCache','unified',r.parent/'r16/series/14-cpu.patch')

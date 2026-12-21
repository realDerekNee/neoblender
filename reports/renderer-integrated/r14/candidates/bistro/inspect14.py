"""Inspect only the registered four training projects. No rendering, no holdouts."""
from pathlib import Path
import sys,json,bpy
sys.path.insert(0,str(Path.cwd()/'.integrate/rc14'))
from project_mode14 import features,choose
assert not bpy.app.autoexec_fail
scene=bpy.context.scene
state=features(scene)
links=[]
for material in bpy.data.materials:
    nodes=material.node_tree
    if not nodes:continue
    for n in nodes.nodes:
        for param in ('Roughness','Metallic'):
            socket=n.inputs.get(param)
            if socket and socket.type=='VALUE' and socket.is_linked and socket.links[0].from_socket.type=='RGBA':
                links.append([material.name,n.type,param,socket.links[0].from_node.type])
try:
    route=choose(state)
except ValueError:
    route='rejected'
print('PROBE_FEATURES '+json.dumps(dict(route=route,state=state,film_exposure=scene.cycles.film_exposure,
    view_exposure=scene.view_settings.exposure,linked=len(links),rgba=links),ensure_ascii=False),flush=True)

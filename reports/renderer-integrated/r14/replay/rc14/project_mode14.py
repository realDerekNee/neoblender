"""Choose before rendering, using cycles input sockets only. No name, asset ID, image or elapsed time."""
import json

def active(tree,kind):
    if tree is None:return None
    outputs=[node for node in tree.nodes if node.type==kind and node.is_active_output]
    for out in sorted(outputs,key=lambda n:n.target!='CYCLES'):
        if out.target in ('ALL','CYCLES'):
            s=out.inputs[0]
            return s.links[0].from_node if s.is_linked else None

def features(sc):
    # Instance export cannot represent node-controlled strength or a linked environment.
    links=[]
    for ob in sc.objects:
        if ob.type!='LIGHT' or ob.hide_render:continue
        em=active(ob.data.node_tree,'OUTPUT_LIGHT')
        if em is not None and (em.type!='EMISSION' or em.inputs[1].is_linked):
            kind=em.type
            if em.type=='EMISSION':kind=em.inputs[1].links[0].from_node.type
            links.append(kind)
    bg=active(sc.world.node_tree,'OUTPUT_WORLD') if sc.world else None
    return dict(light_inputs=sorted(links),world_input=not bg or bg.type!='BACKGROUND' or bool(bg.inputs[1].is_linked),
                compositor=bool(sc.render.use_compositing and sc.compositing_node_group is not None),
                camera=sc.camera.name,frame=sc.frame_current)

def choose(info):
    if info['world_input'] or info['light_inputs']:
        if info['compositor']:raise ValueError('linked light or world requires production, whose Combined output cannot replace an active compositor')
        return 'production'
    return 'instanced'

if __name__=='__main__':
    import bpy
    if bpy.app.autoexec_fail:raise RuntimeError('incomplete project')
    print('PROJECT_INPUTS',json.dumps(features(bpy.context.scene)))

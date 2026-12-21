"""Keep the chosen Monte Carlo seed across dependency graph evaluation in a single Blender invocation."""
import json
import sys

def bind_seed(sc):
    data=sc.animation_data
    action=getattr(data,'action',None)
    muted=[]
    for layer in getattr(action,'layers',()):
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    if curve.data_path=='cycles.seed' and not curve.mute:
                        curve.mute=True
                        muted.append(curve.data_path)
    if muted:sc.update_tag()
    return dict(scene=sc.name,frame=sc.frame_current,muted=muted)

def verify(records,config,st):
    plan=[]
    for spec in config['sweep'].split(','):
        spp,seed,count=map(int,spec.split(':'))
        plan.extend([[spp,seed,st['frame']]]*count)
    assert len(records)==1
    state=records[0]
    assert state['scene']==st['scene'] and state['frame']==st['frame']
    assert all(x=='cycles.seed' for x in state['muted'])
    assert state['job']==config['sweep'] and state['actual']==plan

def install():
    import bpy
    from bpy.app.handlers import persistent
    config=json.loads(sys.argv[-1])
    assert config['backend']=='cycles' and config['profile']=='scene'
    total=sum(int(x.split(':')[2]) for x in config['sweep'].split(','))
    state={}
    @persistent
    def on_load(_):
        assert not state
        state.update(bind_seed(bpy.context.scene),job=config['sweep'],actual=[])
        print('INTEGRATED_SEED_START '+json.dumps(state),flush=True)
    @persistent
    def on_init(scene,*_):
        state['actual'].append([scene.cycles.samples,scene.cycles.seed,scene.frame_current])
        if len(state['actual'])==total:
            print('INTEGRATED_SEED_END '+json.dumps(state),flush=True)
    bpy.app.handlers.load_post.append(on_load)
    bpy.app.handlers.render_init.append(on_init)
    # Project.py still checks transport, seed and sample count after every render.
if __name__=='__main__':install()

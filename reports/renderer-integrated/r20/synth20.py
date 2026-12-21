from common20 import *
import numpy as np,sysconfig
label,_,first,second,depth,*names=sys.argv[1:]
out=start(label)
tree=w/'src'
if second in ('density','serial','progress'):
    import subprocess as sp
    assert first=='candidate' and (w/'current').read_text().strip()==stages[first]
    assert not sp.check_output(['git','diff','--name-only',stages[first],stages[second],'--','bench'])
else:
    assert (w/'current').read_text().strip()==stages[second]
inputs=out/'inputs'
inputs.mkdir()
cmd=[l.blender,'-b','--factory-startup','-Y','-t','4','--python-exit-code','1']
env=dict(NB_MATERIAL_NODES=1,NB_PACK_IMAGES=1,NB_LARGE_ATLAS=1,NB_CLAMP_INDIRECT=1,NB_PHYSICS_REFERENCE=0,INTEGRATED_FOOTPRINT=1)
bench=tree/'bench'
bind(second,'instanced')
fixture=out/'six.py'
fixture.write_text((bench/'integrated/instance_query_fixture.py').read_text().replace('scene.cycles.max_bounces = 3','scene.cycles.max_bounces = '+str(int(depth))))
l.launch(out/'build',cmd+['-P',fixture,'--',inputs],env)
for name in names:
    dest=out/name
    dest.mkdir()
    cfg=dict(scene=name,blend=str(inputs/(name+'.blend')),height=405,out=str(dest),profile='scene',view_layer='ViewLayer',bulk_mesh=True,edits=None,seal=False,pillow=sysconfig.get_paths()['purelib'])
    l.launch(out/(name+'-capture'),cmd+['-P',bench/'integrated/compat/instance_entry.py','-P',bench/'huge/instanced.py','--',json.dumps(cfg)],env)
    rows={}
    for stage in (first,second):
        exe=bind(stage,'instanced')
        if stage=='serial':env.update(NB_LIMIT_SERIAL=1,NB_PROGRESS_BANDS=1)
        trace=l.launch(out/(name+'-'+stage),[exe,dest,12,17431,3,'trial'],env)
        res,=[json.loads(x[7:]) for x in trace.stdout.splitlines() if x.startswith('RESULT ')]
        assert res['metal_rt'] and res['spp']==12 and len(res['ms'])==3
        if stage==second and second=='serial':
            assert res['stages']==1 and res['serial_scheduled']
            from dispatch20 import audit_dispatch
            assert min(e['submissions'] for e in audit_dispatch(res))>1
        if stage==second:assert res['wave_bands']>=1 and 0<max(res['submission_ms'])<300 and min(res['submission_ms'])>0
        files=sorted(dest.glob('trial-*.film'))
        assert len(files)==3
        pixels=np.fromfile(files[-1],'<f4').reshape(res['height'],res['width'],-1)/12
        assert np.isfinite(pixels).all() and pixels[:,:,:3].max()>0
        row=dict(trace=res,hashes=list(map(l.digest,files)),tree=l.head)
        if stage==first:prior=pixels.copy()
        else:
            if int(depth)==6:assert res['stages']>1 and any(res['continuations'][0])
            row['max_diff']=float(abs(prior-pixels).max())
            l.write(row,out/(name+'-'+stage+'.json'))
            np.testing.assert_allclose(prior,pixels,rtol=1e-5,atol=2e-5)
        for path in files:retire(path)
        rows[stage]=row
        l.write(rows,out/(name+'-test.json'))
        l.log(name,stage,res['stages'],row.get('max_diff'),max(res.get('submission_ms') or [0]),res.get('wave_bands'))

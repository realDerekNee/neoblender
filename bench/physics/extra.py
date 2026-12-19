import sys
from fixtures import *
from run import run
for tag in sys.argv[1:]:
    seeds=[17431,69061,91387]
    if tag=='volume':
        box=scene(dict(p=plane(3,mat(0))),spp=64)
        box['world'].update(camera_background=[1]*3,fog_density=1.,fog_color=[0,.5,1.],
            fog_box=dict(center=[0,0,1],size=[4,4,1],smoke_scale=0,phase=0))
        run('volume-light','volume',custom={'box':box})
    if tag=='prep':
        for name,opts in [('prep',''),('unfiltered','UNFILTERED=1')]:
            run('production-scenes-prepared',name,'cornell clamp100 port2 port60 bounce direct matched area di32',opts)
    if tag=='split':
        for label,mode in [('filterOff','CAUSTICS_SHARP=1'),('delta','CAUSTICS_DELTA=1')]:
            run('renderer-caustics',label,'matched clamp100 roughglass bounce direct port2 port60',mode,False,seeds,512)
    if tag=='needle':
        small={}
        for key in ['direct','bounce']:
            q=build()['cases'][key]
            q['spp']=128
            q['lights']=[lamp(1,0,2,.04,math.pi*.64)]
            small['tiny'+key]=q
        for n in ['renderer-core','renderer-caustics','video-denoise','video-10x','volume-light','production-scenes','render-studio']:
            run(n,'needle',custom=small,seeds=seeds)
        run('renderer-caustics','needleSharp',settings='CAUSTICS_SHARP=1 CAUSTICS_DELTA=1',custom=small,seeds=seeds)
    if tag=='variants':
        for label,mode in [('fused','WAVEFRONT=0'),('lobes','CORE_LOBES=1')]:
            run('fixed-core',label,'matched clearChannel millimeters1 glass',mode)


    if tag=='factor':
        for label,opt in [('clampOnly','KEEPCLAMP'),('blurOnly','KEEPBLUR')]:
            run('production-scenes-prepared',label,'clamp100 port2 port60 bounce direct roughglass matched',
                'UNFILTERED=1 '+opt+'=1',False,seeds,512)

"""Additional checks for the two revisions pushed while the first run was in flight."""
from run import run,refs,work
from fixtures import *
import sys,os
final=os.getenv('PHYS_FINAL')=='1'
for tag in sys.argv[1:]:
    assert refs[tag]==(work/(tag+'.sha')).read_text().strip()
    run(tag,'heads' if final else 'latest')
    if tag=='renderer-core':
        seeds=[17431,69061,91387]
        cfg='ADAPTIVE=0.01 DENOISER=quality CORE_LOBES=1 CORE_FOCUS=12 CORE_REFINE=80 CORE_SURROUND=8 CORE_EARLY_SPAN=1 CORE_DIFFUSE=0 CORE_AUX=selective CORE_ROI=16 CORE_GLASS_AUX=albedo CORE_DIM=4 CORE_RECT=2 CORE_STABLE=3 CORE_DARK=1 CORE_OPAQUE_REFINE=48'
        keep='area bounce direct di32 cornell port2 port60'
        for mode,den in [('r48raw',False),('r48',True)]:
            run(tag,mode,keep,cfg,den,seeds,160)
        run(tag,'spatial','di17 di32 di65','CORE_DI=spatial',False,seeds,128)
    if tag=='volume-light':
        data={}
        for key in ('box','absorber','flight'):
            ob=dict(p=plane(3,mat(0,alpha=.5)))
            q=scene(ob,spp=256)
            vol=dict(center=[0,0,1],size=[4,4,1],smoke_scale=0,phase=0)
            q['world'].update(camera_background=[1]*3,fog_density=1.,fog_color=[0,.5,1.],fog_box=vol)
            if key!='box':
                vol.update(size=[6,6,1.9],liquid=dict(center=[0,0,1],size=[4,4,1],shell_center=[0,0,1],
                    shell_size=[5,5,1.5],scatter=[0,0,0],absorb=[.15,.6,1.4],g=0,guide=None,ior=1.33))
                q['world'].update(fog_density=0,volume_bounces=1 if key=='flight' else 0)
            data[key]=q
        run(tag,'mediumFinal' if final else 'medium',custom=data)

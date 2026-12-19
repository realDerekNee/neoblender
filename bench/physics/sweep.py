"""Matched-radiance controls around the pilot's dark-material test."""
import json
from run import run,work
from fixtures import build
cases={}
for w,rho,factor in [(192,.8,1.),(192,.69,.025),(192,.71,.025)]:
    c=build()['cases']['di32']
    c['objects']['p']['material']['base_color']=[rho]*3
    for light in c['lights']: light['energy']*=factor*.8/rho
    c.update(w=w,h=w)
    cases[f'di32_w{w}a{int(100*rho)}']=c
cfg=json.loads((work/'r48/renderer-core/settings.json').read_text())
recipe=' '.join(k[3:]+'='+v for k,v in cfg.items() if k!='NB_BENCH_LOCK')
for label,d in [('scaleRaw',False),('scaleBeauty',True)]:
    run('renderer-core',label,settings=recipe,custom=cases,seeds=[17431,69061,91387],spp=160,denoise=d)
for label,d in [('noDimRaw',False),('noDimBeauty',True)]:
    run('renderer-core',label,settings=recipe+' CORE_DIM=0',custom=cases,seeds=[17431,69061,91387],spp=160,denoise=d)

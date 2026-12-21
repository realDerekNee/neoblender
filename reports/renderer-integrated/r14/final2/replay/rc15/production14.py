"""Common automatic route for projects whose light graph cannot be instanced."""
import sys, json, shutil, statistics
from pathlib import Path
import numpy as np
from scene_profile import require_saved
from project_route15 import choose

def route(l,src,base):
    cmd=[l.blender,'-b','--factory-startup','-Y','--disable-depsgraph-on-file-load','-t','4',src,
         '--python-exit-code','1','-P','.integrate/rc15/project_mode14.py']
    result=l.launch(base/'route',cmd,dict(INTEGRATED_FOOTPRINT='1'))
    info,=[json.loads(line[15:]) for line in result.stdout.splitlines() if line.startswith('PROJECT_INPUTS ')]
    backend=choose(info)
    l.write(dict(backend=backend,features=info,source=l.digest(src)),base/'route.json')
    l.log('project graph',info,'->',backend)
    return backend,info

def transport(scene,st):
    limits=scene['limits']
    assert limits['clamp']==[st['sample_clamp_direct'],st['sample_clamp_indirect']]
    assert limits['blur']==st['blur_glossy']
    assert limits['bounces']==[st['diffuse_bounces'],st['glossy_bounces'],st['transmission_bounces']]
    assert limits['transparent_bounces']==st['transparent_max_bounces']
    assert limits['volume_bounces']==st['volume_bounces'] and scene['bounces']==st['max_bounces']
    assert scene['frame']==st['frame'] and [scene['width'],scene['height']]==st['res']

def capture(l,key,src,base,scratch,st,job,env):
    assert not st['compositor']
    from capture_finish13 import complete
    from run import require_panoramas, light_proposal
    cfg=dict(out=str(scratch),name=key,height=1080,runs=3,chunks=1,ref=False,seed=17431,part=0,parts=1)
    env.update(NB_BENCH_MEASURE_LAUNCH=1,NB_BENCH_TIMEOUT_S=180,NB_RENDER_CORE=0,NB_CORE_TRACE=0,
         NB_ADAPTIVE=0,RAYON_NUM_THREADS=5,NB_CLAMP_INDIRECT=int(st['sample_clamp_indirect']>0),
         NB_FILTER_GLOSSY=int(st['blur_glossy']>0),NB_OIDN_DEVICE='metal',NB_DENOISER='quality',NB_OIDN_PREFILTER='accurate')
    data=job('capture',[l.blender,'-b','--factory-startup','-Y','--disable-depsgraph-on-file-load','-t','5',src,
        '--python-exit-code','2','-P','bench/production/capture.py','--',json.dumps(dict(cfg,spp=0,tag='capture_scene'))])
    maps=complete(scratch,data)
    l.write(maps,base/'material-maps.json')
    scene=require_panoramas(scratch)
    transport(scene,st)
    proposal=light_proposal(scene)
    if proposal!='auto':env['NB_STILL_GLOBAL_LIGHTS']=proposal
    proof={k:scene[k] for k in ('limits','width','height','bounces','frame')}
    proof.update(proposal=proposal,source=l.digest(src),files={f.name:l.digest(f) for f in scratch.iterdir() if f.is_file()})
    assert all(proof['files'][k]==v for k,v in maps['files'].items())
    l.write(proof,base/'controls.json')
    def draw(spp,suffix):
        path=base/('trace'+suffix)
        out=base/('post'+suffix)
        out.mkdir()
        tag='neo_'+str(spp)
        config=dict(cfg,spp=spp,tag=tag,profile='scene',capture_linear=True,smooth_falloff=True,sun_sampling='split',light_sampling=proposal)
        n=job(path.name,[l.binary.parent/'production',json.dumps(config)])
        require_saved(st,dict(config,**n))
        assert n['device']=='metal' and n['denoiser']=='oidn-quality-metal' and n['seeds']==[17431]*3
        assert [n['width'],n['height']]==st['res'] and len(n['ms'])==3 and min(n['ms'])>0
        assert len(n['denoise_ms'])==3 and min(n['denoise_ms'])>0
        shutil.move(scratch/(tag+'.f32'),out/'2.rgb')
        shutil.move(scratch/(tag+'.png'),out/'first.png')
        l.write(dict(sha=l.digest(out/'2.rgb'),spp=spp,seed=17431),out/'proof.json')
        return n['ms']
    return draw

def check(l,root,lease,verify,st,t,suffix,read):
    from extra_proof13 import result
    assert not st['compositor']
    req,_=verify(root/'capture',lease)
    assert req['program']==l.digest(l.blender) and t['source']['source'] in req['command']
    controls=l.read(root/'controls.json')
    transport(controls,st)
    assert controls['source']==t['source']['sha256']
    maps=l.read(root/'material-maps.json')
    assert len(maps['files'])==maps['verified']
    assert all(controls['files'][k]==v for k,v in maps['files'].items())
    assert all('map'+str(i)+'.png' in maps['files'] for i in maps['referenced'])
    req,msg=verify(root/('trace'+suffix),lease)
    config=json.loads(req['command'][-1])
    assert req['program']==l.digest(l.binary.parent/'production') and req['flags']['NB_OIDN_DEVICE']=='metal'
    assert config['spp']==t['cap'] and config['seed']==t['seed']==17431 and config['runs']==3 and config['capture_linear']
    assert config['smooth_falloff'] is True and config['light_sampling']==controls['proposal']
    n=read('trace')
    require_saved(st,dict(config,**n))
    assert n['device']=='metal' and n['denoiser']=='oidn-quality-metal' and n['seeds']==[17431]*3
    assert [n['width'],n['height']]==st['res'] and len(n['ms'])==3 and min(n['ms'])>0
    assert n['ms']==t['ms'] and min(n['denoise_ms'])>0
    out=root/('post'+suffix)
    proof=l.read(out/'proof.json')
    assert proof==dict(sha=l.digest(out/'2.rgb'),spp=t['cap'],seed=17431)
    return proof['sha'],statistics.median(n['trace_ms'][1:]),statistics.median(n['denoise_ms'][1:])

"""Scene-saved transport, raw RGB from timed output, one FIFO ticket per project."""
import sys,json,statistics,shutil
from pathlib import Path
import numpy as np
from scene_profile import require_parts,require_saved
def run(l,s):
    sys.path.insert(0,str(l.root/'bench/production'))
    from run import require_panoramas,light_proposal
    from scene_profile import require_parts
    saved=l.from_file(l.o,s)
    src=Path(saved['path'])
    controls=l.o/'production'/s
    dest=controls/'complete'
    dest.mkdir(exist_ok=False)
    rc=l.read(controls/'receipt.json')
    assert l.digest(src)==saved['sha256']==rc['source'] and rc['linear']==l.digest(controls/'common.npy')
    b=l.root/'target/production'/s/'int11'
    require_parts(saved,b,rc['row'])
    ref=l.load(controls/'common.npy')
    png=l.load(b/'cycles_512r.png')
    assert l.digest(b/'cycles_512r.png')==rc['image']
    out=l.root/'target/production'/s/'int13complete'
    out.mkdir(exist_ok=False)
    cfg=dict(out=str(out),name=s,height=1080,runs=3,chunks=1,ref=False,seed=42,part=0,parts=1)
    env=dict(NB_BENCH_MEASURE_LAUNCH=1,NB_PHYSICS_REFERENCE=0,NB_BENCH_TIMEOUT_S=180,NB_RENDER_CORE=1,NB_ADAPTIVE=0,
             RAYON_NUM_THREADS=5,NB_CLAMP_INDIRECT=int(saved['sample_clamp_indirect']>0),NB_FILTER_GLOSSY=int(saved['blur_glossy']>0))
    def execute(kind,spp):
        tag=kind+('_'+str(spp) if spp else '_scene')
        folder=dest/tag
        job=dict(cfg,spp=spp,tag=tag)
        if spp:job.update(profile='scene',capture_linear=True)
        if kind=='neo':
            job.update(smooth_falloff=True,sun_sampling='split',light_sampling=proposal)
            if proposal!='auto':env['NB_STILL_GLOBAL_LIGHTS']=proposal
            if s=='classroom':env['NB_CORE_BANDS']='small';job['band_policy']='small'
            cmd=[l.binary.parent/'production',json.dumps(job)]
        else:
            cmd=[l.blender,'-b','--factory-startup','-Y','--disable-depsgraph-on-file-load','-t','5',src,
                 '--python-exit-code','2','-P',f'bench/production/{kind}.py','--',json.dumps(job)]
        res=l.launch(folder,cmd,env)
        row,=[json.loads(k[7:]) for k in res.stdout.splitlines() if k.startswith('RESULT ')]
        data={**job,**row}
        l.write(data,folder/'result.json')
        if kind=='capture':return data
        require_saved(saved,data)
        assert len(row['ms'])==3 and row['seeds']==[42]*3 and min(row['ms'])>0
        assert row['height']==ref.shape[0] and row['width']==ref.shape[1] and row['exposure']==rc['row']['exposure']
        if kind=='cycles':
            assert row['device']==rc['row']['device'] and row['denoise'] and row['blender']==saved['blender'] and row['frame']==rc['row']['frame']
        else:
            assert row['device']=='metal' and row['denoiser']=='oidn-quality-metal'
        raw=folder/(tag+'.f32');pic=folder/(tag+'.png')
        for path in (raw,pic):shutil.move(out/path.name,path)
        frame=l.load(raw,ref.shape)
        data.update(warm_ms=statistics.median(row['ms'][1:]))
        line=dict(scene=s,head=l.head,tag=kind,seed=42,cap=spp,owner=l.owner,clean=l.eligible,reference=rc['linear'],input=rc['source'],
                  raw=l.digest(raw),display=l.digest(pic),row=data,linear=l.score(frame,ref),image=l.score(l.load(pic,png.shape),png))
        l.write(line,folder/'record.json')
        l.log(s,tag,data['warm_ms'],line['linear']['noise_pct'],line['linear']['bias_pct'],line['linear']['worst_pct'])
        return line
    cy=execute('cycles',32)
    from capture_finish13 import complete
    capture=execute('capture',0)
    maps=complete(out,capture)
    l.write(maps,dest/'material-maps.json')
    l.log(s,'verified maps',maps['verified'])
    scene=require_panoramas(out)
    assert scene['limits']['clamp']==l.settings(saved)[0][:2] and scene['limits']['blur']==saved['blur_glossy']
    proposal=light_proposal(scene)
    l.write(dict(proposal=proposal,limits=scene['limits'],use_light_tree=scene.get('use_light_tree'),
                 input=l.digest(src),files={p.name:l.digest(p) for p in out.iterdir() if p.is_file()}),dest/'capture.json')
    for spp in ([8,12,32,64,96] if s=='monster' else [8,12,32,64,104,144]):
        l.require_budget(9+spp*(.67 if s=='monster' else .48))
        n=execute('neo',spp)
        if spp>=32 and l.passes(n['linear'],cy['linear']):break

if __name__=='__main__':
    import lane13 as l
    import frozen13
    frozen13.verify()
    label=sys.argv[1]
    assert label in ('monsterfull','classroomfull')
    assert l.owner and l.api.LOCK.read_text().strip()==l.owner
    l.budget=330
    l.eligible=l.eligibility()
    l.write(dict(owner=l.owner,head=l.head,scene=label,exclusive=l.eligible,limit=l.budget),l.o/('lease-'+label+'.json'))
    if not l.eligible:raise SystemExit(75)
    run(l,label.removesuffix('full'))

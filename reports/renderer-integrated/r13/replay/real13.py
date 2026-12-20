"""Scene-saved transport, raw RGB from timed output, one FIFO ticket per project."""
import sys,json,statistics,shutil
from pathlib import Path
import numpy as np
from scene_profile import require_parts,require_saved
def reference(l,s):
    pre=l.report/'integrated/r11'
    source=l.from_file(l.o,s)
    assert l.digest(source['path'])==source['sha256']==l.from_file(pre,s)['sha256']
    b=l.root/'target/production'/s/'int11'
    f=l.o/'production'/s
    f.mkdir(exist_ok=True,parents=True)
    r=l.read(b/'cycles_512r.json')
    require_parts(source,b,r)
    assert r['device']==['Apple M4 Pro (GPU - 20 cores)'] and r['blender']==source['blender']
    assert r['ref'] and r['spp']*len(set(r['seeds']))==512 and not r['denoise'] and r['parts']==4
    assert (r['height'],r['frame'])==(1080,1)
    files={}
    halves=[]
    for n in range(4):
        p=b/f'cycles_512r.{n}.linear'
        part=l.read(b/f'cycles_512r.p{n}.json')
        assert part['device']==r['device'] and part['blender']==r['blender'] and not part['denoise']
        assert part['chunks']==len(set(part['seeds']))==4
        files[p.name]=l.digest(p)
        assert files[p.name]==r['linear_sha256'][n]
        im=np.fromfile(p,dtype='<f8').reshape(r['height'],r['width'],4)[::-1,:,:3]/8.
        assert np.isfinite(im).all()
        if n<2:halves.append(im.copy())
        else:halves[n%2]+=im
    assert len(set(files.values()))==4
    a,c=[l.load(b/f'cycles_512r.{ch}.png') for ch in 'ab']
    split=l.score(a,c)
    ref=(halves[0]+halves[1])/2.
    g=f/'common.npy';np.save(g,ref.astype('<f4'))
    png=b/'cycles_512r.png'
    # Verify both independent untimed streams. Local timings and linear scores
    # always use only the local Mac mini 512-spp reference.
    d=pre/'independent'/s
    cross=l.root/'.integrate/r11-cross'/s
    meta=l.read(d/'check.json')
    ab=l.read(d/'streams.json')
    assert meta['reference_only'] and meta['local_seeds']==r['seeds'] and set(r['seeds']).isdisjoint(meta['seeds'])
    assert ab['linear_clamp_filter']==r['controls'] and ab['bounds']==r['path_limits'] and ab['profile']=='scene'
    assert meta['raw_sha256']==l.digest(cross/l.read(cross/'state.json')['file'])
    assert l.digest(png)==r['png_sha256']
    imgs=[cross/f'all-{i}.npy' for i in range(2)]
    assert [l.digest(p) for p in imgs]==ab['groups_sha256']
    x=l.score(*[l.load(p)/255 for p in imgs])
    assert abs(x['psnr']-ab['cross_db'])<1e-5 and x['psnr']>40 and ab['spp_each']==3072
    print(s,'reference-only cross PSNR',x['psnr'])
    l.write(dict(cross_db=x['psnr'],streams=ab,source=source['sha256'],files=files,row=r,linear=l.digest(g),image=l.digest(png),split=split,independent=l.score(*halves)),f/'receipt.json')
    print(s,ref.shape,'display split',split['psnr'],'linear mean',ref.mean(),flush=True)
def run(l,s):
    sys.path.insert(0,str(l.root/'bench/production'))
    from run import require_panoramas,light_proposal
    from scene_profile import require_parts
    saved=l.from_file(l.o,s)
    src=Path(saved['path'])
    dest=l.o/'production'/s
    rc=l.read(dest/'receipt.json')
    assert l.digest(src)==saved['sha256']==rc['source'] and rc['linear']==l.digest(dest/'common.npy')
    b=l.root/'target/production'/s/'int11'
    require_parts(saved,b,rc['row'])
    ref=l.load(dest/'common.npy')
    png=l.load(b/'cycles_512r.png')
    assert l.digest(b/'cycles_512r.png')==rc['image']
    out=l.root/'target/production'/s/'int13'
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
        if kind=='capture':return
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
    execute('capture',0)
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
    import lane13
    for name in ['monster','classroom']:reference(lane13,name)

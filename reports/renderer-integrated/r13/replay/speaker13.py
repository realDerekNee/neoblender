"""Complete the independent Cycles raw reference without repeating rejected intervals."""
def prepare(l):
    import os,json,shutil
    name='speaker_light'
    src=l.from_file(l.o,name)
    f=l.o/'references'/name
    work=f/'chunks'
    work.mkdir(parents=True,exist_ok=True)
    script=l.root/'bench/cycles_ref_chunked.py'
    worker=l.root/'.integrate/worker12.py'
    png=f/'common.png'
    args=dict(integration_audit=True,out=str(png),w=1280,h=720,spp=8192,chunk=512,device='METAL',work=str(work),source_script=str(script),original_hash=l.digest(script))
    def go(base,opts):
        l.require_budget(33)
        return l.launch(base,[l.blender,'-b','--factory-startup','-Y','-t','4',src['path'],'--python-exit-code','1','-P',worker,'--',json.dumps(opts)],
            dict(CYCLES_METAL_SPECIALIZATION_LEVEL=0,CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1))
    times=[];offsets=[];files={};transport=None
    for start in [0,1024,5120,6144,7168,9216,10240,11264]:
        folder=f/f'part-{start:05}'
        if start<8192:
            prior=l.old/'references'/name/folder.name
            z=l.read(prior.with_suffix('.json'))
            assert not prior.with_suffix('.rejected').exists() and 'DISCARD' not in prior.with_suffix('.log').read_text()
            assert z['head']==(l.old/'revision.txt').read_text().strip()
            assert z['script']==l.digest(script) and z['worker']==l.digest(worker) and z['source']==l.digest(src['path'])==src['sha256']
        else:
            prior=folder
            q=go(f/f'raw-{start:05}',dict(args,start=start,work=str(folder),spp=16384))
            z,=[json.loads(k.split(' ',1)[1]) for k in q.stdout.splitlines() if k.startswith('BLOCKS_OK ')]
            z.update(head=l.head,source=src['sha256'],script=l.digest(script),worker=l.digest(worker),hashes={p.name:l.digest(p) for p in folder.glob('*.exr')})
        assert z['start']==start and z['end']==start+1024 and z['seconds']>0
        l.check(z['transport'],src)
        if transport is None:transport=z['transport']
        assert transport==z['transport']
        l.write(z,folder.with_suffix('.json'))
        times.append(z['seconds'])
        for k in (start,start+512):
            key=f'chunk_{k:06}_512.exr'
            assert z['hashes'][key]==l.digest(prior/key)
            if not (work/key).exists():
                if prior==folder:os.link(prior/key,work/key)
                else:shutil.copyfile(prior/key,work/key)
            assert l.digest(work/key)==z['hashes'][key]
            files[key]=z['hashes'][key];offsets.append(k)
    assert len(set(files.values()))==len(offsets)==16
    q=go(f/'combine',dict(args,accepted=offsets))
    row,=[json.loads(k[11:]) for k in q.stdout.splitlines() if k.startswith('CYCLESJSON ')]
    assert row['transport']==transport and len(set(row['chunk_means']))==16
    row.update(first_ms=sum(times)*1000,warm_ms=sum(times)*1000,untimed_reference=True)
    l.write(dict(head=l.head,source=src['sha256'],png=l.digest(png),linear=l.digest(png.with_suffix('.npy')),args=args,row=row,
         chunks=files,source_script=l.digest(script),worker=l.digest(worker),independent_parts_s=times,offsets=offsets,specialization=0),f/'receipt.json')

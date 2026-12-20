"""One fresh reference interval and the first timed pair, without reusing the failed combine."""
from pathlib import Path
import csv,json,os
import lane13 as l
import frozen13
import shutil
from frozen13 import OUT

name='speaker_light'
f=OUT/'references'/name
original=OUT.parent/'r13'
prior_folder=original/'references'/name
parts=[0,1024,6144,7168,9216,10240,11264]
new=12288
worker=l.root/'.integrate/worker12.py'
script=l.root/'bench/cycles_ref_chunked.py'
src=l.from_file(l.o,name)
def previous():
    prior=l.read(original/'lease-speaker.json')
    assert prior['exclusive'] and int(prior['owner'])==91869
    rejected=[int(x['offset']) for x in csv.DictReader((prior_folder/'first16.csv').open()) if x['passed']!='True']
    assert rejected==[5120] and 'rejected 1 inconsistent chunk' in (prior_folder/'combine/run.log').read_text()
    out=[]
    for k in parts:
        z=l.read(prior_folder/f'part-{k:05}.json')
        if k<8192:
            base=l.old/'references'/name/f'part-{k:05}'
            assert not base.with_suffix('.rejected').exists()
            assert 'DISCARD' not in base.with_suffix('.log').read_text()
            assert z==l.read(base.with_suffix('.json'))
        else:
            folder=prior_folder/f'raw-{k:05}'
            req=l.read(folder/'request.json')
            log=(folder/'run.log').read_text()
            assert prior['owner']==req['owner'] and prior['head']==req['head']==z['head']
            assert req['exclusive_preflight'] is True and req['program']==l.digest(l.blender)
            assert ' lock 91869 ' in log and ' end 91869 0' in log and 'DISCARD' not in log
        assert z['script']==l.digest(script) and z['worker']==l.digest(worker)
        assert z['source']==src['sha256']==l.digest(src['path'])
        assert z['end']==k+1024 and z['start']==k and z['seconds']>0
        l.check(z['transport'],src)
        for off in (k,k+512):
            key=f'chunk_{off:06d}_512.exr'
            chunk=prior_folder/'chunks'/key
            assert l.digest(chunk)==z['hashes'][key]
            (f/'chunks').mkdir(exist_ok=True,parents=True)
            dest=f/'chunks'/key
            if not dest.exists():shutil.copyfile(chunk,dest)
            assert l.digest(dest)==z['hashes'][key]
        out.append(z)
    assert all(z['transport']==out[0]['transport'] for z in out)
    return out

def prepare():
    assert not (f/'receipt.json').exists()
    accepted=previous()
    work=f/'chunks'
    raw=f/f'part-{new:05}'
    assert not raw.exists()
    png=f/'common.png'
    args=dict(integration_audit=True,out=str(png),w=1280,h=720,spp=8192,chunk=512,
              device='METAL',work=str(work),source_script=str(script),original_hash=l.digest(script))
    def go(folder,opts):
        l.require_budget(35)
        return l.launch(folder,[l.blender,'-b','--factory-startup','-Y','-t','4',src['path'],'--python-exit-code','1','-P',worker,'--',json.dumps(opts)],
                        dict(CYCLES_METAL_SPECIALIZATION_LEVEL=0,CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1))
    q=go(f/f'raw-{new:05}',dict(args,start=new,work=str(raw),spp=16384))
    z,=[json.loads(k.split(' ',1)[1]) for k in q.stdout.splitlines() if k.startswith('BLOCKS_OK ')]
    z.update(head=l.head,source=src['sha256'],script=l.digest(script),worker=l.digest(worker),hashes={p.name:l.digest(p) for p in raw.glob('*.exr')})
    assert z['start']==new and z['end']==new+1024 and z['seconds']>0
    assert z['transport']==accepted[0]['transport']
    l.write(z,raw.with_suffix('.json'))
    for key,h in z['hashes'].items():
        os.link(raw/key,work/key)
        assert l.digest(work/key)==h
    accepted.append(z)
    offsets=[off for b in accepted for off in (b['start'],b['start']+512)]
    assert len(set(offsets))==16 and not {5120,5632}.intersection(offsets)
    chunks={k:v for b in accepted for k,v in b['hashes'].items()}
    assert len(chunks)==len(set(chunks.values()))==16
    q=go(f/'combine-final',dict(args,accepted=offsets))
    row,=[json.loads(k[11:]) for k in q.stdout.splitlines() if k.startswith('CYCLESJSON ')]
    assert row['transport']==z['transport'] and len(set(row['chunk_means']))==16
    row.update(untimed_reference=True)
    l.write(dict(head=l.head,source=src['sha256'],png=l.digest(png),linear=l.digest(png.with_suffix('.npy')),
                 args=args,row=row,chunks=chunks,source_script=l.digest(script),worker=l.digest(worker),
                 independent_parts_s=[b['seconds'] for b in accepted],offsets=offsets,specialization=0),f/'receipt.json')

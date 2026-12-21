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
    """Complete only the pixel reduction. All render work finished under the earlier lease."""
    assert not (f/'receipt.json').exists()
    accepted=previous()
    work=f/'chunks'
    raw=f/f'part-{new:05}'
    png=f/'common.png'
    z=l.read(raw.with_suffix('.json'))
    info=l.read(f/'raw-12288/request.json')
    log=(f/'raw-12288/run.log').read_text()
    lease=l.read(OUT/'lease-speaker_light.json')
    assert lease['owner']==info['owner']=='39956' and lease['exclusive'] and info['exclusive_preflight']
    assert info['head']==lease['head']==z['head']==(OUT/'pilot-revision.txt').read_text().strip()
    assert ' lock 39956 ' in log and ' end 39956 0' in log and not any(k in log for k in ('DISCARD','CPU fallback','kIOGPU','GPU Hang','Metal retry'))
    assert info['program']==l.digest(l.blender)
    assert z['source']==src['sha256'] and z['script']==l.digest(script) and z['worker']==l.digest(worker)
    assert z['start']==new and z['end']==new+1024 and z['seconds']>0 and z['transport']==accepted[0]['transport']
    for key,h in z['hashes'].items():assert l.digest(raw/key)==l.digest(work/key)==h
    accepted.append(z)
    offsets=[off for b in accepted for off in (b['start'],b['start']+512)]
    assert len(set(offsets))==16 and not {5120,5632}.intersection(offsets)
    chunks={k:v for b in accepted for k,v in b['hashes'].items()}
    assert len(chunks)==len(set(chunks.values()))==16
    check=list(csv.DictReader((f/'pixels.csv').open()))
    assert [int(r['offset']) for r in check]==offsets and all(r['consistent']=='True' for r in check)
    expected=(f/'exr-validation.log').read_text().split('expected RGB ')[1].split()[0]
    args=dict(integration_audit=True,out=str(png),w=1280,h=720,spp=8192,chunk=512,
              device='METAL',work=str(work),source_script=str(script),original_hash=l.digest(script),
              accepted=offsets,sha=chunks,expected_pixels=[r['pixels'] for r in check],expected_mean=expected)
    tool=Path(__file__).with_name('pixels14.py')
    l.require_budget(15)
    folder=f/('combine-pixels' if l.o==OUT else 'combine-delivery')
    q=l.launch(folder,[l.blender,'-b','--factory-startup','-Y','-t','3',src['path'],'--python-exit-code','1','-P',tool,'--',json.dumps(args)])
    row,=[json.loads(k[11:]) for k in q.stdout.splitlines() if k.startswith('CYCLESJSON ')]
    assert row['transport']==z['transport'] and len(set(row['chunk_means']))==16
    assert len(set(t['pixels'] for t in row['decoded']))==16
    l.write(dict(head=l.head,source=src['sha256'],png=l.digest(png),linear=l.digest(png.with_suffix('.npy')),
                 args=args,row=row,chunks=chunks,source_script=l.digest(script),worker=l.digest(worker),
                 reducer=l.digest(tool),independent_parts_s=[b['seconds'] for b in accepted],offsets=offsets,specialization=0),f/'receipt.json')

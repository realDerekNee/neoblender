"""Only use unmeasured input arrays; require an independently stored full set and exact reproduction."""
from common17 import *
import re
def archive(src,folder):
    old=r.parent/'r16/water/water'
    lease,=[x for x in csv.DictReader((old.parent.parent/'leases.csv').open()) if x['label']=='water']
    own=lease['owner']
    assert lease['exit']=='0' and int(lease['lease_s'])<570
    assert l.from_file(old.parent,'water')==src and l.digest(src['path'])==src['sha256']
    assert l.read(old/'cycles/raw.json')['version']=='02f0899d78e3'
    info=l.read(old/'raw/combine.json')
    assert info['spp']==8192 and info['seed']==117 and not info['denoise'] and not info['adaptive']
    target=l.read(old/'reference.json')['reference']
    assert l.digest(old/'raw/linear.npy')==target
    receipt=dict(owner=own,hash=target,source=src['sha256'],inputs=[],means=info['means'],render_version='02f0899d78e3')
    folder.mkdir(exist_ok=False)
    for stage in ('chunk0','chunk2048','chunk4096','chunk6144','combine'):
        path=old/('job-'+stage)
        entry=l.read(path/'request.json')
        assert entry['owner']==own and entry['exclusive_preflight'] and entry['program']==l.digest(l.blender)
        args=entry['command']
        assert Path(args[4]).resolve()==Path(src['path']).resolve() and args[-3]==stage and args[-1]=='scene'
        assert int(entry['flags']['CAUSTICS_REFERENCE_SEED'])==117 and args[-7]=='.integrate/rr15/water-cy13.py'
        log=(path/'run.log').read_text()
        assert ' lock '+own+' ' in log and ' end '+own+' 0' in log
        assert not re.search(r'(?mi)^DISCARD|GPU Hang|kIOGPU|MTLCommandBufferError|CPU fallback|Metal retry',log)
        row=l.read(old/'raw'/(stage+'.json'))
        assert row['transport']==info['transport'] and row['device']=='metal' and row['blender']=='5.3.0'
        assert len(row['gpus'])==1 and 'Apple M4 Pro' in row['gpus'][0]
        l.check(row['transport'],src)
        if stage!='combine':
            assert row['spp']==2048 and row['seed']==117 and row['offset']==int(stage[5:])
            item=old/'raw'/f"chunk_{row['offset']:06}_2048.exr"
            assert item.resolve()==Path(row['path']).resolve()
            dest=folder/item.name
            assert shutil.disk_usage(dest.parent).free>810*2**20
            shutil.copyfile(item,dest)
            assert l.digest(dest)==l.digest(item)
            receipt['inputs'].append(dict(stage=stage,digest=l.digest(item),owner=own,log=l.digest(path/'run.log')))
    assert len({z['digest'] for z in receipt['inputs']})==4
    l.write(receipt,folder.parent/'reference-proof.json')
    return receipt

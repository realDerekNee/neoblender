"""Untimed, independently scored transport checks including tiny emitters."""
from r1common import *
space(934)
stages={tag:l.read(r/'builds'/(tag+'.json'))['tree'] for tag in ('auxR1','speedR1','speedFc','lazy') if (r/'builds'/(tag+'.json')).is_file()}
cpu=l.read(r/'r1cpu.json')
assert stages['auxR1']==cpu['parent']
stages['cpuR1']=cpu['tree']
if (r/'lazyCpu.json').exists():
    info=l.read(r/'lazyCpu.json')
    assert info['parent']==stages['lazy'] and info['patch']==cpu['patch']
    stages['lazyCpu']=info['tree']
binroot=ram/'probe-build'/'ready'
binroot.mkdir(parents=True,exist_ok=True)

import subprocess as sp
pkg=v/'probes/bench/physics'
sys.path.insert(0,str(pkg))
from fixtures import build
from profiles import authored,needle_cases,PORT60,FLAGS
from score import metrics,save
label,_,device,*names=sys.argv[1:]
assert device in ('cpu','metal')
if device=='metal':start(label)
else:(r/label).mkdir()
out=r/label
main=set(build()['cases'])
for name in names:
    assert name in stages
    prog=binroot/name/'physics_probe'
    meta=l.read(r/'builds'/('physical-'+name+'.json'))
    assert meta['tree']==stages[name] and meta['binary']==l.digest(prog)
    l.head=meta['tree']
    for profile in ('product','physics'):
        key=name+'-'+profile
        src=l.o/'post-r10'/(device+'-'+profile)/'integratedR15'
        p=out/key
        p.mkdir()
        for file in ('inputs.json','settings.json'):shutil.copyfile(src/file,p/file)
        data=l.read(p/'inputs.json')
        assert set(data['cases'])==main|set(needle_cases())
        flags=l.read(p/'settings.json')
        required={'NB_'+x.split('=')[0]:x.split('=')[1] for x in FLAGS[profile].split()}
        if device=='metal':required.update(NB_RENDER_CORE='1',NB_WAVEFRONT='1')
        assert flags==required,(flags,required)
        flags['RAYON_NUM_THREADS']='4'
        cmd=[prog,p/'inputs.json',p,device]
        if device=='metal':
            run=l.launch(p,cmd,flags)
        else:
            run=sp.run(cmd,capture_output=True,text=True,env=dict(os.environ,**flags),check=True)
            (p/'run.log').write_text(run.stderr)
        (p/'data.jsonl').write_text(run.stdout)
        records=[json.loads(x) for x in run.stdout.splitlines()]
        images=[x for x in records if 'name' in x]
        assert len(records)==len(images)+24 and len(images)==len(data['cases'])
        for x in images:
            scene=data['cases'][x['name']]
            assert (x['device'],x['spp'],x['seed'],x['denoiser'])==(device,scene['spp'],scene['seed'],'none')
        common=metrics(p,selected=main,port_control=PORT60)
        small=[x for x in metrics(p,selected=set(needle_cases())) if not x['check'].startswith('recip_')]
        for kind,rows,n in [('common',common,45),('needle',small,6)]:
            assert len(rows)==len({q['check'] for q in rows})==n
            save(out/(key+'-'+kind+'.csv'),rows)
            print(device,key,kind,sum(q['passed'] for q in rows),n,[q['check'] for q in rows if not q['passed']],flush=True)

"""Pack only signed-off timing rows and their linear scores. Store the digests of retired pixels."""
from score17 import *
from verify17 import summary
from common17 import l
import importlib.util
def validate(file):
    src=importlib.util.spec_from_file_location(file,r/file)
    module=importlib.util.module_from_spec(src)
    src.loader.exec_module(module)
    return module
validate('production-score17.py').run()
projects=validate('project-score17.py').projects()
if projects:table(projects,r/'projects.csv')
allrows=[]
for owner,label in good.items():
    folder=r/label
    if (folder/'cycles/record.json').is_file():
        ok={a['stage'] for a in product(label)}
        c=read(folder/'cycles/record.json')
        for rec in sorted(folder.glob('*/record.json')):
            z=read(rec)
            tag=z['tag']
            if tag not in ok:continue
            folder1=rec.parent
            hot,=[json.loads(x[10:]) for x in (folder1/'run.log').read_text().splitlines() if x.startswith('BENCH_HOT ')]
            a=z['row']
            check=read(folder1/'check.json')
            cf=c['row']
            assert z['flags']['NB_SCENE_TRANSPORT']
            allrows.append(dict(scene=z['scene'],owner=owner,label=label,tree=z['head'],tag=tag,engine='gpu_bench',binary=build(tag,'gpu_bench'),
                source=z['input'],cy_source=c['input'],output=z['raw'],control=c['raw'],ref=c['reference'],reference_spp=8192,
                clean=z['clean'] and c['clean'],profile='scene',controls=z['flags']['NB_SCENE_TRANSPORT'],seed=z['seed'],
                cap=z['cap'],actual=a.get('avg_spp'),cy_spp=c['cap'],cycles_build=cf['version'],metal=a['device']=='metal' and cf['device']=='METAL',
                times=hot['ms'],cycles_times=cf['measured_ms'],ms=a['warm_ms'],cy_ms=cf['warm_ms'],
                neo=z['linear'],cycles=c['linear'],numeric=check['pass_noise_bias'],guide=z['flags'].get('NB_GUIDE_MODE','default')))
        continue
    if not (folder/'reference.json').is_file():continue
    if not (folder/'cycles/result.json').exists():continue
    c=read(folder/'cycles/result.json')['result']
    for rec in sorted([folder/'quality.json']+list(folder.glob('*/quality.json'))):
        if not rec.exists():continue
        z=read(rec)
        tag=z['stage']
        inst='budgets' in z
        if inst:
            p=read(folder/'post/result.json')['result']
            digest=p['rows'][-1]['sha']
            details=z['budgets']
        else:
            digest=read(rec.parent/'post/proof.json')['sha']
            details=read(rec.parent/'trace/result.json')['result']['controls']
        allrows.append(dict(scene=z['scene'],owner=owner,label=label,tree=z['tree'],tag=tag,engine='instanced' if inst else 'production',
            binary=z['binary'],source=z['source']['sha256'],output=digest,control=c['rows'][0]['rgb_sha256'],ref=z['reference'],reference_spp=512,
            clean=True,profile='scene',controls=c['transport'],effective=details,seed=z['seed'],cap=z['cap'],cy_spp=c['rows'][0]['spp'],
            cycles_build=c['version'],metal=c['transport']['rt']=='ON' and c['transport']['backend']=='GPU',
            times=z['ms'],cycles_times=z['cy_ms'],ms=z['warm'],cy_ms=z['cy_warm'],neo=z['neo'],cycles=z['cycles'],numeric=z['quality']))
recomputed=summary(allrows,good,trees)
write(allrows,r/'paired.json')
write(recomputed,r/'recomputed.json')
print(len(allrows),'pairs recorded')

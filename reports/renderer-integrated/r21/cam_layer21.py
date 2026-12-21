"""Per-frame verification of one and only one authenticated renderer per exported layer."""
from pathlib import Path
import json,os,subprocess as sp,sys
def register(arguments,expected):
    if not expected:return None
    assert Path(arguments[0]).name=='Blender'
    config=json.loads(arguments[-1])
    assert config['live'] and config['count']==3 and config['seed'] in (17431,7927)
    assert os.environ['R21_CHECK_UNIFORM']=='1'
    assert config['spp']==48 and config['uniform'] and config['denoise'] and config['guides']
    assert config['profile']=='scene' and config['live_shared'] and config['height']==1080
    folders=config['layer_sources']
    limits=json.loads(os.environ['R17_LAYER_LIMITS'])
    assert set(limits)==set(folders)
    exe=Path(arguments[-3]).resolve().parents[2]/'target/release/examples/instanced'
    assert exe.resolve()==Path(expected).resolve()
    choices={}
    for n,(name,source) in enumerate(folders.items()):
        p=Path(source).resolve(strict=True)
        assert p.name=='layer'+str(n) and p.parent.parent==Path(os.environ['I21_JOBDIR']).resolve()
        assert p.is_dir() and str(p)==source
        for budget in limits[name]:
            assert int(budget)>0
            choices[f'{exe} {p} {budget} {config["seed"]} 3 live']=name
    return choices
def accept(allowed,pid,seen,seen_now,command):
    layer=allowed.get(command)
    if layer is None or layer in seen_now or seen.setdefault(layer,pid)!=pid:
        raise RuntimeError('unexpected or duplicate instance layer process')
    seen_now.add(layer)
    return layer
def account(allowed,pid,seen,now):
    s=sp.check_output(['ps','-ww','-p',str(int(pid)),'-o','command='],text=True).strip()
    first=pid not in seen.values()
    name=accept(allowed,pid,seen,now,s)
    if first:print('LIVE_LAYER',pid,name,file=sys.stderr,flush=True)

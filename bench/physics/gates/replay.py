"""Run in the audit repository after fetching the frozen commits. Synthetic data only."""
import ast
import csv
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def function(ref, path, names, patch=None, **context):
    text = subprocess.check_output(['git','show',ref+':'+path],text=True)
    if patch:
        with TemporaryDirectory(dir='.audit') as tmp:
            file = Path(tmp)/path
            file.parent.mkdir(parents=True)
            file.write_text(text)
            source = Path(__file__).resolve().parent/(patch+'.patch')
            subprocess.run(['patch','-p1','-s','-i',str(source)],cwd=tmp,check=True)
            text = file.read_text()
    tree = ast.parse(text)
    tree.body = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(tree.body)==len(names)
    exec(compile(tree,path,'exec'),context)
    return context


def write(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def integrated(folder, patched):
    scenes = ['phone_dark','perfume_glass','speaker_light']
    all_names = scenes+['classroom','monster','volume','water','film']
    seeds = [365,2027,7919]
    methods = function('fe05fc1','bench/integrated/summary.py',
                       ['read_csv','reference_checks','aggregate'],patch='integrated' if patched else None,
                       csv=csv,math=math,
                       SCENES=scenes,SEEDS=seeds,NAMES=all_names)
    write(folder/'physics/metal-reference.csv',
          [dict(check=str(i),run='metal-reference',passed='True') for i in range(45)])
    rows=[dict(scene=s,recipe='neo_x',qualified=True,neo_s=1,cycles_s=2) for s in all_names]
    keys=[f'{s}-neo_x-{seed}' for s in scenes for seed in seeds]
    keys += [f'water-neo_x-{seed}' for seed in [42,171,353]] + ['volume','classroomx','monsterx']
    for pct in [0,100,float('inf')]:
        write(folder/'linear/energy.csv',
              [dict(trial=k,NB_PHYSICS_REFERENCE=1,nonfinite=0,mean_pct=pct,worst_pct=pct) for k in keys])
        result=methods['reference_checks'](folder,rows)
        speed=methods['aggregate'](rows,result,True)['full_speedup']
        print('integrated synthetic mean_pct=worst_pct=',pct,'linear gate',result,'full speedup',speed)
        assert result == ((pct==0) if patched else math.isfinite(pct))
        assert bool(speed) == result


def materials(folder, patched):
    code=function('17e38cf','bench/material_nodes/render.py',['score'],np=np)
    a = np.full((4,4,3),.5,np.float32)
    b = a.copy()
    b[::2] += .1
    b[1::2] -= .1
    np.save(folder/'cycles42.npy',a)
    np.save(folder/'cycles83.npy',b)
    with (folder/'neo-0.aov').open('wb') as f:
        np.array([4,4],dtype='<u4').tofile(f)
        (a+.08).astype('<f4').tofile(f)
        np.zeros((4,4,6),dtype='<f4').tofile(f)
    _,(error,noise,other,bias) = code['score'](folder)
    print('materials synthetic rms42, rmsCycles, rms83, signed shift magnitude',
          *(round(x,5) for x in (error,noise,other,bias)))
    def read(path):
        if path.name=='reference.json':
            return dict(spp=64,seeds=[42,83])
        return dict(job={'spp':64},result={'seeds':[117]},sha256={})
    funcs = function('17e38cf','bench/material_nodes/round4.py',['measure'],
                     patch='material-nodes' if patched else None,
                     read=read,score=code['score'],audit=lambda _: (1,0,0,[]),NOTES={})
    row,_=funcs['measure'](folder,'synthetic')
    print('round4 pass',row['passed'],'mean shift relative',round(bias/a.mean(),4))
    assert bool(row['passed']) != patched
    with (folder/'neo-0.aov').open('r+b') as f:
        f.seek(8)
        a.tofile(f)
    assert funcs['measure'](folder,'synthetic')[0]['passed']
    assert error<noise<other and bias/a.mean()>.15


if __name__=='__main__':
    Path('.audit').mkdir(exist_ok=True)
    with TemporaryDirectory(dir='.audit') as tmp:
        for patched in (False,True):
            print('proposed patch' if patched else 'original')
            integrated(Path(tmp),patched)
            materials(Path(tmp),patched)

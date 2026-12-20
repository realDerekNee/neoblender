#!/usr/bin/env python3
"""Freeze candidates, draw once, measure and score. Run from the audit checkout."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import numpy as np

from blind import (ROOT, BUDGETS, canonical, draw, freeze, load, put, verify)
from blind_score import failures, frame_metrics, throughput
from profiles import BASE, FLAGS, PROFILES
from build import build, work
from run import run

BLENDER = '/Applications/Blender.app/Contents/MacOS/Blender'


def batch(pack, p, group, frames):
    ref = group == 'reference'
    b = p['budget']
    seeds = pack['reference_seeds' if ref else 'seeds']
    return {f'{f}_{i}':dict(pack['frames'][f], seed=seed,
                            spp=b['reference' if ref else 'spp'],
                            repeats=b['repeats'] if group=='target' else 0)
            for f in frames for i,seed in enumerate(seeds)}


def config(p, group, cases):
    profile = 'control' if group=='off' else p['profile']
    return dict(cases=cases, cycles={**BASE,**PROFILES[profile]},
                metal=p['tier']=='full', repeats=p['budget']['repeats'] if group=='target' else 0)


def cycles(dest, job, blender):
    dest.mkdir(parents=True, exist_ok=False)
    plan = dest/'plan.json'
    put(plan,job)
    cmd = [blender,'--background','--factory-startup','--python-exit-code','2',
           '--python',str(ROOT/'paired_cycles.py'),'--',str(plan)]
    if job['metal']:
        cmd += ['--cycles-device','METAL']
    with (dest/'blender.log').open('w') as log:
        sp.run(cmd, check=True, stdout=log, stderr=sp.STDOUT)
    if re.search(r'falling back to CPU|command buffer.*error|out of memory|Metal.*failed',
                 (dest/'blender.log').read_text(), re.I):
        raise ValueError(f'Cycles device error in {dest}')


def groups(p):
    return ['target','off'] if p['profile']=='product' else ['target']


def worker(d, receipt, folder, blender):
    lock = Path(os.getenv('NB_BENCH_LOCK','/Users/dereknee/Documents/flowith-space/.gpu-bench.lock'))
    owner = os.getppid()
    def lease():
        if int(lock.read_text())!=owner:
            raise RuntimeError('GPU lease lost')
    lease()
    p,pack = verify(d,receipt)
    records = load(d/'builds.json')
    frames = list(pack['frames']) if folder=='all' else [folder]
    dest = d/'renders'/folder
    dest.mkdir(parents=True,exist_ok=False)
    # Replicate independent geometry and budgets in both engines, including controls.
    cycles(dest/'reference',config(p,'reference',batch(pack,p,'reference',frames)),blender)
    for group in groups(p):
        cases = batch(pack,p,group,frames)
        mode = 'control' if group=='off' else p['profile']
        order = ['cycles', *sorted(records)]
        # Rotate the engine order between frames without changing seeds or budgets.
        shift = list(pack['frames']).index(frames[0]) % len(order)
        for key in order[shift:]+order[:shift]:
            lease()
            if key=='cycles':
                cycles(dest/group/'cycles',config(p,group,cases),blender)
            else:
                rec = records[key]
                binary = rec['binary']
                if (hashlib.sha256((work/binary).read_bytes()).hexdigest()!=rec['probe_sha256']
                        or (work/(binary+'.sha')).read_text().strip()!=p['candidates'][key]):
                    raise ValueError('Binary drift')
                run(binary,str(dest/group),settings=FLAGS[mode],custom=cases,parent_lease=True)
    lease()


def collect(d, p, pack, records, folder, platform=None):
    dest = d/'renders'/folder
    frames = list(pack['frames']) if folder=='all' else [folder]
    images, times = {}, {}
    for group in ['reference',*groups(p)]:
        cases = batch(pack,p,group,frames)
        c = dest/group/'cycles' if group!='reference' else dest/group
        expected = config(p,group,cases)
        if load(c/'plan.json')!=expected:
            raise ValueError('Mismatched plan')
        actual = load(c/'actual.json')
        if set(actual)!=set(cases):
            raise ValueError('Missing Cycles frames')
        for name,v in cases.items():
            row = actual[name]
            if (row['settings']!=dict(expected['cycles'],samples=v['spp'],seed=v['seed'])
                    or len(row['devices'])!=int(expected['metal'])):
                raise ValueError('Cycles device or settings mismatch')
            identity = (row['blender'], tuple(row['devices']))
            if not identity[0] or not all(identity[1]):
                raise ValueError('Missing Cycles version or device name')
            if platform is not None and identity != platform:
                raise ValueError('Cycles version or device changed during the draw')
            platform = identity
        locations = {'cycles':(c,actual)}
        if group!='reference':
            for ref,rec in records.items():
                path = dest/group/rec['binary']
                cfg = load(path/'settings.json')
                cfg.pop('NB_BENCH_LOCK',None)
                mode = 'control' if group=='off' else p['profile']
                flags = dict(NB_RENDER_CORE='1',NB_WAVEFRONT='1')
                flags.update({'NB_'+x.split('=')[0]:x.split('=')[1] for x in FLAGS[mode].split()})
                if (load(path/'inputs.json')['cases']!=cases or cfg!=flags
                        or (path/'revision.txt').read_text().strip()!=p['candidates'][ref]):
                    raise ValueError('Mismatched flags, SHA or input')
                import json
                data = [json.loads(r) for r in (path/'data.jsonl').read_text().splitlines()]
                meta = [r for r in data if 'name' in r]
                rows = {r['name']:r for r in meta}
                if len(meta)!=len(cases) or set(rows)!=set(cases):
                    raise ValueError('Missing Neo frames')
                for name,v in cases.items():
                    r = rows[name]
                    if (r['seed'],r['spp'],r['device'],r['denoiser'])!=(v['seed'],v['spp'],'metal','none'):
                        raise ValueError('Wrong device or probe settings')
                locations[ref] = (path,rows)
        for who,(src,meta) in locations.items():
            for name,v in cases.items():
                image = np.fromfile(src/(name+'.f32'),dtype='<f4').reshape(v['h'],v['w'],3)
                if not np.isfinite(image).all():
                    raise ValueError('Invalid film')
                if who == 'cycles' and not np.isclose(image.mean(), meta[name]['mean'], rtol=1e-6, atol=0):
                    raise ValueError('Cycles film does not match the captured mean')
                images[group,who,name] = image.astype(float)
                times[group,who,name] = meta[name].get('seconds',[])
    return images,times,platform


def score(d,receipt):
    p,pack = verify(d,receipt)
    records = load(d/'builds.json')
    if set(records)!=set(p['candidates']) or any(r['revision']!=p['candidates'][k]
           for k,r in records.items()):
        raise ValueError('Candidate roster changed')
    rows = {k:[] for k in records}
    prev = {}
    platform = None
    off = 'off' if 'off' in groups(p) else 'target'
    for i,frame in enumerate(pack['frames']):
        if p['tier']=='full' or i==0:
            images,times,platform = collect(d,p,pack,records,frame if p['tier']=='full' else 'all',platform)
        a,b = [images['reference','cycles',f'{frame}_{j}'] for j in (0,1)]
        for trial in range(p['budget']['trials']):
            name = f'{frame}_{trial}'
            measurements = {}
            for who in ['cycles',*records]:
                x = images['target',who,name]
                old = prev.get((who,trial)) if p['families'][i] in ('motion-1','motion-2') else None
                m = frame_metrics(x,images[off,who,name],a,b,old)
                m['seconds'] = times['target',who,name]
                measurements[who] = m
                m['failed'] = failures(m,measurements['cycles'])
                if p['families'][i].startswith('motion-'):
                    prev[who,trial] = (x,(a+b)/2)
            for who in records:
                rows[who].append(dict(frame=i,trial=trial,neo=measurements[who],
                                      cycles=measurements['cycles']))
    version,devices = platform
    return {who:dict(revision=records[who]['revision'],draw=receipt,rows=r,
                     blender=version,cycles_devices=list(devices),
                     **throughput(r,p)) for who,r in rows.items()}

def measure(d, receipt, blender, smoke_probes):
    p, pack = verify(d,receipt)
    if smoke_probes and p['tier']!='smoke':
        raise ValueError('Pre-built probes are for unranked dry runs only')
    records = {}
    if (d/'builds.json').exists():
        raise ValueError('Already measured. Keep the record and use score to audit it.')
    with (work/'accept.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for ref,sha in p['candidates'].items():
            if ref=='cycles':
                raise ValueError('Reserved engine name')
            if smoke_probes:
                matches = [load(f) for f in smoke_probes if load(f)['revision']==sha]
                if len(matches)!=1:
                    raise ValueError('Missing or ambiguous smoke probe')
                rec = matches[0]
                if not re.fullmatch('[a-zA-Z0-9_.-]+',rec['binary']):
                    raise ValueError('Invalid binary name')
            else:
                binary = 'blind-'+receipt[:12]+'-'+sha[:12]
                adapter = build(binary,revision=sha,timed=True)
                rec = dict(binary=binary,revision=sha,adapter=adapter,
                           probe_sha256=hashlib.sha256((work/binary).read_bytes()).hexdigest())
            from profiles import validate_transport
            validate_transport(rec['adapter'], [p['profile']])
            records[ref] = rec
    put(d/'builds.json',records)
    for f in (pack['frames'] if p['tier']=='full' else ['all']):
        sp.run(['sh',str(ROOT/'lock.sh'),sys.executable,str(ROOT/'holdout.py'),
                '_worker',str(d),receipt,f,'--blender',blender],check=True)
    result = score(d,receipt)
    put(d/'result.json',result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    cmds = ap.add_subparsers(dest='cmd',required=True)
    for name in ('freeze','draw','run','score','_worker'):
        c = cmds.add_parser(name)
        c.add_argument('folder',type=Path)
        if name=='freeze':
            c.add_argument('--tier',choices=BUDGETS,default='full')
            c.add_argument('--profile',choices=['physics','product'],default='product')
            c.add_argument('refs',nargs='+')
        else:
            c.add_argument('digest',help='previous step SHA-256')
        if name=='_worker':
            c.add_argument('frame')
        if name in ('run','_worker'):
            c.add_argument('--blender',default=BLENDER)
        if name=='run':
            c.add_argument('--smoke-probes',nargs='+',type=Path)
    args = ap.parse_args()
    d = args.folder.resolve()
    if args.cmd=='freeze':
        print(freeze(d,args.refs,args.tier,args.profile))
    elif args.cmd=='draw':
        print(draw(d,args.digest))
    elif args.cmd=='_worker':
        worker(d,args.digest,args.frame,args.blender)
    else:
        if args.cmd=='run':
            result = measure(d,args.digest,args.blender,args.smoke_probes)
        else:
            result = score(d,args.digest)
            if canonical(result)!=canonical(load(d/'result.json')):
                raise ValueError('Saved result differs from recomputation')
        for k,r in result.items():
            print(k, r['reason'], r['speedup'])
        return int(any(r['reason']=='quality' for r in result.values()))


if __name__=='__main__':
    sys.exit(main())

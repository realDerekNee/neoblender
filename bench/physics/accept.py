#!/usr/bin/env python3
"""Compare committed Neo snapshots and Cycles under the same two transport presets."""
import argparse, fcntl, hashlib, json, shutil, subprocess as sp
from pathlib import Path
START = Path.cwd()
from build import build as compile_probe, here, work
from fixtures import build
from profiles import (SEEDS, PAIRS, FLAGS, PORT60, PILOT, cases, paired_cases,
                      plan, needle_cases, dark_cases)
from run import run
from score import load, save, metrics, meanerr, nrmse, np, median_filter, point_sum
from scipy.ndimage import convolve

REFS = [r.split()[0] for r in (here/'heads.txt').read_text().splitlines()]

def cycles(profile, dest, blender, job=None):
    if job is None:
        job = plan(profile)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/'plan.json'
    path.write_text(json.dumps(job, indent=2))
    cmd = ['sh', str(here/'lock.sh'), blender, '--background','--factory-startup',
           '--python-exit-code','2','--python',str(here/'paired_cycles.py'),'--',str(path.resolve())]
    with (dest/'blender.log').open('w') as log:
        sp.run(cmd, check=True, stdout=log, stderr=sp.STDOUT)
    actual = json.loads((dest/'actual.json').read_text())
    for k,c in job['cases'].items():
        expected = dict(job['cycles'], samples=c['spp'], seed=c['seed'])
        if actual[k]['settings'] != expected or (dest/(k+'.f32')).stat().st_size != c['w']*c['h']*12:
            raise ValueError(f'Cycles mismatch for {k}')

def execute(binary, dest, profiles, dark=False, mirror=False, parent_lease=False):
    dest = dest.resolve()
    for profile in profiles:
        run(binary, str(dest/profile), settings=FLAGS[profile], custom=cases(),parent_lease=parent_lease)
    if dark:
        for tag,denoise in [('raw',False),('beauty',True)]:
            run(binary, str(dest/('pilot-'+tag)), settings=PILOT, custom=dark_cases(), denoise=denoise,
                parent_lease=parent_lease)
    if mirror:
        for enabled in [0,1]:
            opts=f'CAUSTICS_SHARP=1 CAUSTICS_DELTA=1 CAUSTICS_MIRROR={enabled}'
            run(binary,str(dest/f'lamp-{enabled}'),settings=opts,custom=needle_cases(),
                parent_lease=parent_lease)

def rgb(dir_, k, c):
    a = load(dir_/(k+'.f32'), c['h'], c['w'])
    if not np.isfinite(a).all():
        raise ValueError(f'Nonfinite output {dir_}/{k}.f32')
    return a

def clipped(on, off):
    # Signed ratio of integrals, never the average of pixel-wise ratios.
    # No clamp in either run of the physical preset.
    total = float(off.sum())
    return 100*(1-float(on.sum())/total) if total > 0 else None

def check_run(path, expected_cases=None, denoiser='none'):
    js = json.loads((path/'inputs.json').read_text())
    expected = cases() if expected_cases is None else expected_cases
    if js['cases'] != json.loads(json.dumps(expected)):
        raise ValueError(f'Input changes in {path}')
    rows = [json.loads(r) for r in (path/'data.jsonl').read_text().splitlines()]
    records = {r['name']:r for r in rows if 'name' in r}
    if set(records)!=set(expected) or len(rows)!=24+len(records) or sum('brdf' in r for r in rows)!=24:
        raise ValueError(f'Incomplete run in {path}')
    for name,c in js['cases'].items():
        r = records[name]
        if (r['spp'],r['seed'],r['device'],r['denoiser']) != (c['spp'],c['seed'],'metal',denoiser):
            raise ValueError(f'Unexpected settings for {name} in {path}')
    return {k:rgb(path,k,c) for k,c in js['cases'].items()}

def tile_error(a,b):
    # Fixed 192-square direct-light stress frame. Four tiles on each axis.
    def averaged(x):
        return x.reshape(4,48,4,48,3).mean((1,3))
    error = 100*np.abs(averaged(a)/averaged(b)-1)
    row,col,channel = np.unravel_index(error.argmax(),error.shape)
    return dict(worst_tile_pct=error.max(), row=row, col=col, channel='RGB'[channel],
                nrmse_pct=nrmse(a,b))

def isolated(a):
    y = a.mean(-1)
    high = (y > 8*median_filter(y,size=3)) & (y > 2*y.mean()) & (y>1e-4)
    return int((high & (convolve(high.astype(int),np.ones((3,3),int),mode='constant')==1)).sum())

def mean_img(images,k):
    return np.mean([images[f'{k}_{seed}'] for seed in SEEDS],axis=0)

def compare_pair(profile,k,paired,a,b,ao,bo):
    x,y = mean_img(a,k),mean_img(b,k)
    d = meanerr(x,y)
    limit = 5 if k in ('port2','port60','bounce') else 2
    ca,cb = clipped(x,mean_img(ao,k)),clipped(y,mean_img(bo,k))
    diff = abs(ca-cb)
    # Half-difference RMS estimates the noise in the two-seed mean.
    def half_error(images):
        delta = images[k+'_'+str(SEEDS[0])]-images[k+'_'+str(SEEDS[1])]
        return 50*np.sqrt(np.mean(delta**2)/np.mean(y**2))
    spatial = nrmse(x,y)
    return dict(profile=profile,case=k,spp_per_seed=paired[f'{k}_{SEEDS[0]}']['spp'],
        neo=x.mean(),cycles=y.mean(),delta_pct=d,nrmse_pct=spatial,limit_pct=limit,
        neo_half_error_pct=half_error(a),cycles_half_error_pct=half_error(b),
        spatial_passed=bool(spatial<=6),
        neo_clip_pct=ca,cycles_clip_pct=cb,clip_gap_pp=diff,
        passed=bool(abs(d)<=limit and diff<=1))

DARK_MODES = ('oidn-quality-metal', 'oidn-quality')


def dark_mode(rec, label):
    # Older audit manifests required explicit Metal OIDN. Never auto-accept
    # the fallback observed in a log as the intended backend.
    expected = rec.get('dark_denoiser', DARK_MODES[0])
    if expected not in DARK_MODES or label not in ('pilot-raw', 'pilot-beauty'):
        raise ValueError('Unknown dark probe or quality denoiser')
    return expected if label == 'pilot-beauty' else 'none'


def report(root, rec):
    name = rec['binary']
    dest = root/name
    profiles = rec['profiles']
    paired = paired_cases()
    rows, pairs, energy, stress, summary = [], [], [], [], []
    for profile in profiles:
        folder = dest/profile/name
        def validated(mode):
            directory = dest/mode/name
            if (directory/'revision.txt').read_text().strip()!=rec['revision']:
                raise ValueError(f'SHA mismatch in {directory}')
            cfg = json.loads((directory/'settings.json').read_text())
            cfg.pop('NB_BENCH_LOCK',None)
            expected = {'NB_RENDER_CORE':'1','NB_WAVEFRONT':'1'}
            expected.update({'NB_'+s.split('=')[0]:s.split('=')[1] for s in FLAGS[mode].split()})
            if cfg!=expected: raise ValueError(f'Wrong transport flags in {directory}')
            return check_run(directory)
        a = validated(profile)
        off = 'control' if profile=='product' else profile
        ao = validated(off) if off != profile else a
        b, bo = {}, {}
        for key, images in [(profile,b),(off,bo)]:
            ref = root/'cycles'/key
            job = plan(key, legacy=rec.get("adapter") != "native-r6")
            if json.loads((ref/'plan.json').read_text()) != json.loads(json.dumps(job)):
                raise ValueError(f'Cycles input mismatch for {key}')
            actual = json.loads((ref/'actual.json').read_text())
            for k,c in paired.items():
                if actual[k]['settings'] != dict(job['cycles'],samples=c['spp'],seed=c['seed']):
                    raise ValueError(f'Cycles preset mismatch for {k}')
                images[k] = rgb(ref,k,c)
        core = metrics(folder,selected=set(build()['cases'])-{'cornell'},
                       cornell_pair=(mean_img(a,'cornell'),mean_img(b,'cornell')),port_control=PORT60)
        if len(core)!=45: raise ValueError(f'Expected 45 common gates, got {len(core)}')
        rows.extend(core)
        for k in a:
            energy.append(dict(profile=profile,case=k,neo_mean=a[k].mean(),neo_control=ao[k].mean(),
                neo_clip_pct=clipped(a[k],ao[k]),cycles_mean=b[k].mean() if k in b else '',
                cycles_control=bo[k].mean() if k in b else '',
                cycles_clip_pct=clipped(b[k],bo[k]) if k in b else '',
                negative=int((a[k]<-1e-6).sum()),isolated=isolated(a[k])))
        for k in PAIRS:
            pairs.append(compare_pair(profile,k,paired,a,b,ao,bo))
        needle = [r for r in metrics(folder,selected=set(needle_cases()))
                  if not r['check'].startswith('recip_')]
        stress.extend(needle)
        scored = [r for r in pairs if r['profile']==profile]
        artifacts = [r for r in energy if r['profile']==profile]
        clean = not any(r['negative'] or r['isolated'] for r in artifacts)
        summary.append(dict(profile=profile, common=sum(r['passed'] for r in core),
             spatial=sum(r['spatial_passed'] for r in scored),
             compared=sum(r['passed'] for r in scored), stress=sum(r['passed'] for r in needle),
             clean=clean, energy_passed=clean and all(r['passed'] for r in core+scored+needle),
             image_passed=all(r['spatial_passed'] for r in scored)))
    if rec['dark']:
        pilot, tiles = [], []
        for label in ('pilot-raw','pilot-beauty'):
            directory = dest/label/name
            expected = json.loads(json.dumps(dark_cases()))
            for v in expected.values(): v['denoise'] = label=='pilot-beauty'
            if (directory/'revision.txt').read_text().strip()!=rec['revision']:
                raise ValueError(f'Pilot SHA mismatch in {directory}')
            denoiser = dark_mode(rec, label)
            for key,frame in check_run(directory,expected,denoiser).items():
                tiles.append(dict(run=label,case=key,**tile_error(frame,point_sum(expected[key]))))
            cfg = json.loads((directory/'settings.json').read_text())
            cfg.pop('NB_BENCH_LOCK', None)
            flags = {'NB_RENDER_CORE':'1','NB_WAVEFRONT':'1'}
            flags.update({'NB_'+k:v for k,v in (t.split('=') for t in PILOT.split())})
            if cfg != flags:
                raise ValueError(f'Changed pilot flags in {directory}')
            values = [r for r in metrics(directory) if r['check'].endswith('_channel')]
            if len(values)!=6: raise ValueError('Expected six matched-luminance probes')
            pilot.extend(values)
            peak = [max(r['value'] for r in values if f'a{rho}_' in r['check']) for rho in (69,71)]
            gap = abs(peak[0]-peak[1])
            pilot.append(dict(run=label,branch=name,check='cliff',value=gap,limit=0.1,unit='pp',
                              passed=gap<=0.1,note='gap in worst absolute channel bias'))
        save(dest/'pilot.csv',pilot)
        save(dest/'pilot-tiles.csv',tiles)
        for r in summary: r['pilot_passed']=all(v['passed'] for v in pilot)
    if rec.get('mirror'):
        lamps = []
        for enabled in [0,1]:
            d = dest/f'lamp-{enabled}'/name
            check_run(d,needle_cases())
            cfg = json.loads((d/'settings.json').read_text())
            paths = (d/'run.log').read_text().count('caustic-eye: mirror')
            if (cfg.get('NB_CAUSTICS_MIRROR')!=str(enabled) or
                cfg.get('NB_CAUSTICS_SHARP')!='1' or cfg.get('NB_CAUSTICS_DELTA')!='1' or
                (d/'revision.txt').read_text().strip()!=rec['revision'] or
                json.loads((d/'inputs.json').read_text())['cases']!=json.loads(json.dumps(needle_cases())) or
                paths!=enabled*sum('bounce' in k for k in needle_cases())):
                raise ValueError(f'Unconfirmed mirror specialization in {d}')
            lamps.extend(x for x in metrics(d) if not x['check'].startswith('recip_'))
        save(dest/'lamp.csv',lamps)
        for r in summary:
            r['lamp_passed']=all(x['passed'] for x in lamps if x['run']=='lamp-1')
    for r in summary:
        r['passed'] = r.get('lamp_passed',True) and r['energy_passed'] and r['image_passed'] and r.get('pilot_passed',True)
    for key, data in [('checks',rows),('cycles',pairs),('energy',energy),('needle',stress),('summary',summary)]:
        save(dest/(key+'.csv'),data)
    for r in summary:
        print(name, r['profile'], f"{r['common']}/45 physical, {r['compared']}/9 Cycles mean, {r['spatial']}/9 spatial, {r['stress']}/6 needle",
              'pilot='+str(r.get('pilot_passed','off')),flush=True)
    return all(r['passed'] for r in summary)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True, help='New output directory, or an existing output with --score')
    ap.add_argument('--repo',default=str(START),help='Repository providing committed git objects')
    ap.add_argument('--profile', choices=['physics','product','both'],default='both')
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--ref',action='append',help='Git ref, repeatable. Defaults to HEAD.')
    group.add_argument('--all',action='store_true',help='Use the seven local origin tracking refs')
    ap.add_argument('--cycles-from',help='Reuse a completed run’s cycles/ folder, revalidate settings and inputs')
    ap.add_argument('--blender',default='/Applications/Blender.app/Contents/MacOS/Blender')
    ap.add_argument('--mirror',action='store_true',help='Test the renderer-caustics sharp+delta mirror specialization separately')
    ap.add_argument('--dark',action='store_true',help='Also run the core pilot raw and denoised stress checks')
    ap.add_argument('--dark-denoiser', choices=DARK_MODES,
                    help='Require the named quality backend for --dark (default oidn-quality-metal)')
    ap.add_argument('--score',action='store_true',help='Read results from --out without compiling or rendering')
    args = ap.parse_args()
    if args.dark_denoiser and (not args.dark or args.all or args.score):
        ap.error('--dark-denoiser requires an explicit --dark measurement without --all or --score')
    dest = (START/args.out).resolve()
    manifest = dest/'manifest.json'
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    if args.score:
        records = json.loads(manifest.read_text())
        if not records: raise ValueError('No targets')
        return 0 if all([report(dest,r) for r in records]) else 1
    repo = (START/args.repo).resolve()
    targets = REFS if args.all else args.ref or ['HEAD']
    profiles = ['physics','product'] if args.profile=='both' else [args.profile]
    modes = profiles+(['control'] if 'product' in profiles else [])
    dest.mkdir(parents=True,exist_ok=False)
    records = []
    for i,ref in enumerate(targets):
        sha = sp.check_output(['git','-C',str(repo),'rev-parse','--verify','--end-of-options',
                               ref+'^{commit}'],text=True).strip()
        cpu = sp.check_output(["git","-C",str(repo),"show",sha+":crates/neoblender-render/src/pathtracer.rs"])
        records.append(dict(ref=ref,revision=sha,r6=b"fn glossy_limit()" in cpu,binary=f'probe-{i}-{sha[:12]}',profiles=profiles,
                            dark=args.dark and (not args.all or ref.endswith('/renderer-core')),
                            dark_denoiser=args.dark_denoiser or DARK_MODES[0],
                            mirror=args.mirror and (not args.all or ref.endswith('/renderer-caustics'))))
    if "product" in profiles and len({r["r6"] for r in records}) != 1:
        ap.error("Run targets with different product defaults in separate output folders")
    legacy = not records[0]["r6"]
    manifest.write_text(json.dumps(records,indent=2))
    # Never share an extraction directory between builds. Guard the shared
    # target and binary until the last probe process has read it.
    with (work/'accept.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for p in modes:
            if args.cycles_from:
                src = (START/args.cycles_from).resolve()/'cycles'/p
                if json.loads((src/'plan.json').read_text()) != json.loads(json.dumps(plan(p,legacy=legacy))):
                    raise ValueError(f'Cannot reuse incompatible Cycles inputs for {p}')
                shutil.copytree(src,dest/'cycles'/p)
            else:
                cycles(p,dest/'cycles'/p,args.blender,plan(p,legacy=legacy))
        results = []
        for r in records:
            print(r['ref'],r['revision'],flush=True)
            binary = r['binary']
            r['adapter'] = compile_probe(binary,revision=r['revision'],source_repo=repo)
            if (r["adapter"]=="native-r6") != r["r6"]:
                raise ValueError("target transport and Cycles settings disagree")
            r['probe_sha256'] = hashlib.sha256((work/binary).read_bytes()).hexdigest()
            manifest.write_text(json.dumps(records,indent=2))
            execute(binary,dest/binary,modes,r['dark'],r['mirror'])
            results.append(report(dest,r))
    return 0 if all(results) else 1

if __name__=='__main__':
    raise SystemExit(main())

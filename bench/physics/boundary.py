"""Optional receiver-size sensitivity probe for a --dark run."""
import argparse, fcntl, hashlib, json
from accept import START, PILOT, build, check_run, metrics, run, save, work

FLAGS = PILOT.replace('CORE_DIM=4','CORE_DIM=0')

def frames(beauty):
    c=build()['cases']['di32']
    c['objects']['p']['material']['base_color']=[.43]*3
    for light in c['lights']:
        light['energy']*=.019*.8/.43
    return {f'di32_w{w}_{seed}':dict(c,w=w,h=w,spp=160,seed=seed,denoise=beauty)
            for w in [62,63,64,65,96,192] for seed in [17431,69061,91387]}

def test(root,rec,rescore=False):
    name=rec['binary']
    if not rescore and hashlib.sha256((work/name).read_bytes()).hexdigest()!=rec['probe_sha256']:
        raise ValueError('Probe changed since the --dark run')
    rows=[]
    for tag,beauty in [('boundaryRaw',False),('boundaryOIDN',True)]:
        cases=frames(beauty)
        d=root/tag/name
        if not rescore:
            run(name,str(d.parent.resolve()),settings=FLAGS,denoise=beauty,custom=cases)
        env=json.loads((d/'settings.json').read_text())
        env.pop('NB_BENCH_LOCK',None)
        expected={'NB_RENDER_CORE':'1','NB_WAVEFRONT':'1'}
        expected.update({'NB_'+k:v for k,v in (s.split('=') for s in FLAGS.split())})
        if (d/'revision.txt').read_text().strip()!=rec['revision'] or env!=expected:
            raise ValueError(f'Wrong revision or settings in {d}')
        check_run(d,cases,'oidn-quality-metal' if beauty else 'none')
        checks=[r for r in metrics(d) if r['check'].endswith('_channel')]
        if len(checks)!=len(cases): raise ValueError('Incomplete size sweep')
        rows.extend(checks)
        peaks=[max(r['value'] for r in checks if f'_w{w}_' in r['check']) for w in (63,64)]
        print(name,tag,'63/64 peak channel error in %',*peaks)
    save(root/name/'boundary.csv',rows)
    return all(r['passed'] for r in rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,help='Original accept.py --dark output directory')
    ap.add_argument('--score',action='store_true')
    args=ap.parse_args()
    root=(START/args.out).resolve()
    subjects=[r for r in json.loads((root/'manifest.json').read_text()) if r['dark']]
    if not subjects: ap.error('Run with --dark first')
    with (work/'accept.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return 0 if all([test(root,r,args.score) for r in subjects]) else 1

if __name__=='__main__':
    raise SystemExit(main())

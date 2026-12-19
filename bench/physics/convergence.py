"""Optional high-spp rerun. Keep the original fixed-budget scores intact."""
import argparse, fcntl, hashlib, json
from accept import (START, FLAGS, check_run, compare_pair, cycles, plan, rgb, run, save, work)

def high(profile, spp):
    spec=plan(profile)
    spec['cases']={k:dict(c,spp=spp) for k,c in spec['cases'].items()
                   if k.partition('_')[0] in ('port2','port60')}
    return spec

def render(root, rec, spp, blender):
    out=root/f'ports-{spp}'
    name=rec['binary']
    if hashlib.sha256((work/name).read_bytes()).hexdigest()!=rec['probe_sha256']:
        raise ValueError('The probe has been rebuilt. Run the original preset again.')
    modes=rec['profiles']+(['control'] if 'product' in rec['profiles'] else [])
    for label in modes:
        dst=out/'cycles'/label
        job=high(label,spp)
        if not (dst/'actual.json').exists():
            print('Cycles', label, spp, flush=True)
            cycles(label,dst,blender,job)
        d=out/name/label
        if not (d/name/'data.jsonl').exists():
            run(name,str(d.resolve()),settings=FLAGS[label],custom=job['cases'])

def score(root, rec, spp):
    out=root/f'ports-{spp}'
    name=rec['binary']
    def read(label):
        c=out/'cycles'/label
        spec=high(label,spp)
        actual=json.loads((c/'actual.json').read_text())
        if json.loads((c/'plan.json').read_text())!=json.loads(json.dumps(spec)):
            raise ValueError(f'Unexpected job in {c}')
        reference={}
        for k,v in spec['cases'].items():
            if actual[k]['settings']!=dict(spec['cycles'],samples=spp,seed=v['seed']):
                raise ValueError(f'Cycles preset mismatch for {k}')
            reference[k]=rgb(c,k,v)
        d=out/name/label/name
        if (d/'revision.txt').read_text().strip()!=rec['revision']:
            raise ValueError(f'Wrong revision in {d}')
        flags=json.loads((d/'settings.json').read_text())
        flags.pop('NB_BENCH_LOCK',None)
        expected={'NB_RENDER_CORE':'1','NB_WAVEFRONT':'1'}
        expected.update({'NB_'+k:v for k,v in (s.split('=') for s in FLAGS[label].split())})
        if flags!=expected:
            raise ValueError(f'Wrong flags in {d}')
        return check_run(d,spec['cases']), reference
    rows=[]
    for profile in rec['profiles']:
        a,b=read(profile)
        ao,bo=read('control') if profile=='product' else (a,b)
        for k in ('port2','port60'):
            row=compare_pair(profile,k,high(profile,spp)['cases'],a,b,ao,bo)
            rows.append(row)
            print(name,profile,k,spp,'spp',f"mean {row['delta_pct']:+.4f}% spatial {row['nrmse_pct']:.4f}%")
    save(out/name/'convergence.csv',rows)
    return all(r['passed'] and r['spatial_passed'] for r in rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,help='Directory of the original accept.py run')
    ap.add_argument('--spp',type=int,default=16384)
    ap.add_argument('--score',action='store_true')
    ap.add_argument('--blender',default='/Applications/Blender.app/Contents/MacOS/Blender')
    args=ap.parse_args()
    if args.spp<=512:
        ap.error('Use more than 512 samples per seed for the convergence diagnostic')
    root=(START/args.out).resolve()
    targets=json.loads((root/'manifest.json').read_text())
    if not targets: raise ValueError('Empty manifest')
    results=[]
    with (work/'accept.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for rec in targets:
            if not args.score:
                render(root,rec,args.spp,args.blender)
            results.append(score(root,rec,args.spp))
    return 0 if all(results) else 1

if __name__=='__main__':
    raise SystemExit(main())

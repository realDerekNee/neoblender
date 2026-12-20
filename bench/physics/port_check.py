"""Recheck native port regressions from accept.py data. Does not certify speed or a product preset."""
import argparse
import csv
import json

from accept import START, report
from convergence import score as convergence
from profiles import PAIRS


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def fixed_spatial(scores):
    """Both presets must keep every non-port scene at the original budget."""
    expected = {(mode, scene) for mode in ('physics', 'product') for scene in PAIRS}
    seen = {(row['profile'], row['case']) for row in scores}
    if len(scores) != len(expected) or seen != expected:
        raise ValueError('Incomplete or duplicate two-preset scores')
    return all(row['spatial_passed'] == 'True' for row in scores
               if row['case'] not in ('port2', 'port60'))


def check(root, rec, high=None):
    if rec['adapter'] not in ('native-r6','native-r7') or set(rec['profiles'])!={'physics','product'}:
        raise ValueError('Need a native two-preset port, including the unclamped control.')
    report(root,rec)
    path = root/rec['binary']
    summary = {r['profile']:r for r in rows(path/'summary.csv')}
    product = {r['check']:r for r in rows(path/'checks.csv') if r['run']=='product'}
    cycles = {r['case']:r for r in rows(path/'cycles.csv') if r['profile']=='product'}
    physics = summary['physics']
    passed = (physics['energy_passed']=='True' and
              all(int(summary[m]['common']) == 45 and int(summary[m]['stress']) == 6
                  and summary[m]['energy_passed'] == 'True' for m in ('physics','product')) and
              all(product[k]['passed']=='True' for k in
                  ('matched','millimeters1','millimeters2','clearChannel','negative','nonfinite'))
              and all(r['passed']=='True' for r in cycles.values())
              and abs(float(cycles['clamp100']['neo_clip_pct'])) < 1e-6
              and abs(float(cycles['clamp100']['cycles_clip_pct'])) < 1e-6)
    if rec['dark']:
        passed = passed and physics['pilot_passed']=='True'
    if high:
        # Require the native budget on all other scenes and the high-spp rerun
        # on both glass ports. Preserve all original numbers and pass flags.
        spatial = fixed_spatial(rows(path/'cycles.csv'))
        converged = convergence(high,rec,16384)
        passed = passed and spatial and converged
    print(rec['ref'],rec['revision'][:12],'port regression',passed,
          'fixed-budget physics',physics['passed'],'product',summary['product']['passed'])
    return passed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, help='Full two-preset accept.py run')
    ap.add_argument('--high', help='Optional convergence.py root with ports-16384/')
    ap.add_argument('--require-dark', action='store_true', help='Reject records without raw and beauty dark probes')
    opts = ap.parse_args()
    dest = (START/opts.out).resolve()
    records = json.loads((dest/'manifest.json').read_text())
    if not records:
        raise ValueError('Missing candidates')
    if opts.require_dark and not all(r.get('dark') for r in records):
        raise ValueError('Missing --dark measurements')
    results = [check(dest,r,(START/opts.high).resolve() if opts.high else None) for r in records]
    return int(not all(results))


if __name__=='__main__':
    raise SystemExit(main())

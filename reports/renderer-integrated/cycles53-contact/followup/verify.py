"""Offline consistency checks on retained measurements. No renderer or raw buffers needed."""
from collections import Counter
import csv
import hashlib
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
SEEDS = {3391, 4483, 5653, 6571, 9103, 11311, 13669, 19373}
ARMS = ('baseline', 'candidate')


def rows(name):
    with (ROOT / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((ROOT / (name + '.json')).read_text())


def speaker():
    commands = rows('speaker-commands')
    assert len(commands) == 18
    for row in commands:
        for k in ('trace_peak_ms', 'oidn_peak_ms'):
            assert 0 < float(row[k]) < 100
        assert int(row['max_paths']) <= 65536
    for arm in ARMS:
        subset = [r for r in commands if r['side'] == arm]
        assert len(subset) == 9 and {int(r['seed']) for r in subset} == SEEDS | {1709}
        black, = [r for r in subset if r['material'] == 'blackbody']
        assert black['seed'] == '1709'
    by_seed = rows('speaker-regions')
    summary = rows('speaker-summary')
    assert len(by_seed) == 96 and len({r['region'] for r in summary}) == len(summary) == 12
    for r in summary:
        boxes = [v for v in by_seed if v['region'] == r['region']]
        assert len(boxes) == 8 and {int(v['seed']) for v in boxes} == SEEDS
        for arm in ARMS:
            count = 0
            for box in boxes:
                sharp = float(box[arm + '_edge']) >= min(.90, float(box['cycles_edge']) - .02)
                ok = sharp and float(box[arm]) <= float(box['cycles'])
                assert str(ok) == box[arm + '_pass']
                count += ok
            assert count == int(r[arm + '_pass'])
        diff = [float(b['candidate']) - float(b['baseline']) for b in boxes]
        assert isclose(mean(diff), float(r['delta_mean']), abs_tol=1e-12)
        assert sum(v > 0 for v in diff) == int(r['worse'])


def skin():
    w = load('monster-witness')
    assert w['box'] == [470, 587, 144, 136] and w['serial']
    data = rows('monster')
    assert len(w['runs']) == len(data) == 4
    assert [(p['seed'], p['side']) for p in w['runs']] == [
        (7927, 'before'), (7927, 'after'), (17431, 'after'), (17431, 'before')]
    for p, r in zip(w['runs'], data):
        assert int(r['seed']) == p['seed'] and r['side'] == p['side']
        assert p['spp'] == 32 and p['sha256'] == r['rgb']
        assert p['commands']['valid'] and 0 < p['commands']['max_ms'] < 100
        png = ROOT / (r['side'] + '-' + r['seed'] + '.png')
        assert hashlib.sha256(png.read_bytes()).hexdigest() == r['png']
        assert int(r['n']) == 144 * 136 * 3
        for k in ('AB_linear', 'A_linear', 'B_linear', 'display'):
            error = sqrt(float(r[k + '_sse']) / int(r['n']))
            assert isclose(error, float(r[k + '_rmse']))
    for seed in ('7927', '17431'):
        a, b = [next(r for r in data if r['side'] == s and r['seed'] == seed)
                for s in ('before', 'after')]
        for ref in ('AB', 'A', 'B'):
            for measure in ('bias_pct', 'linear_rmse', 'linear_mae'):
                key = ref + '_' + measure
                assert abs(float(a[key])) < abs(float(b[key]))
        assert float(b['display_rmse']) < float(a['display_rmse'])


def tests():
    ledger = rows('tests')
    assert len(ledger) == len({t['name'] for t in ledger}) == 428
    assert all(t['status'] == 'ok' for t in ledger)
    assert Counter(t['run'] for t in ledger) == {'host':341, 'qa1':59, 'qa2':28}
    rerun = load('restored-host')
    assert {t['name'] for t in ledger if t['run'] != 'host'} == set(rerun['not_rerun'])
    assert sum(t['passed'] for t in rerun['groups']) == rerun['offline_passed'] == 473


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit("Run without -O")
    tests()
    speaker()
    skin()
    print('OK: test ledger, command limits, 96 paired speaker regions, 4 raw skin windows')

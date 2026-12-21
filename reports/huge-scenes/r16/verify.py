"""Offline audit of Junk Shop R16. Does not launch Blender or any renderer."""
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FROZEN = '556902f7f6995a235da414600b6c153308e971a6'
CANDIDATE = '7591f2f18d721ac425cc82986185c6a7e2f56cb5'
ASSETS = {
    'benchmark': '197988106ac3232219cf62d2b26de9541a8326fde960abd0718e043049467afb',
    'splash': '33191670ef370dcaa5fa2483c7d75abc9b8ce106ecea33cd155dbfc95ff649d2',
}


def read(name):
    return json.loads((ROOT / name).read_text())


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-7), (a, b)


def median(v):
    return statistics.median(v[1:])


def verify_old():
    old = read('history.json')
    assert old['frozen'] == FROZEN
    for key in ('r12', 'mini'):
        h = old[key]
        w = h['warm_summary']
        assert len(h['sum']) == (4 if key == 'r12' else 3)
        for i, total in enumerate(h['sum']):
            close(sum(h[k][i] for k in ('trace_host', 'handoff', 'post')), total)
        for k in ('cycles', 'gpu', 'sum', 'gpu_resolve_included', 'handoff', 'post'):
            close(w[k], median(h[k]))
        close(w['stage_ratio'], median(h['cycles']) / median(h['sum']))
        close(w['gpu_per_sample'], median(h['gpu']) / h['spp'][0])
    trial = list(csv.DictReader((ROOT / 'mini/junk-trials.csv').read_text().splitlines()))
    assert [r['tag'] for r in trial] == ['cycles', 'instanced']
    for row, name in zip(trial, ('cycles', 'sum')):
        assert row['head'] == old['preflight'] and row['owner'] == '76247'
        close(float(row['ms']), old['mini']['warm_summary'][name])
    return old


def verify_pixels(name, data):
    import numpy as np

    def image(rel, sha):
        path = ROOT / name / rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        x = np.fromfile(path, '<f4').reshape(1080, 2160, 3).astype(float)
        assert np.isfinite(x).all()
        return x

    def check(x, ref, reported):
        diff = x - ref
        mu = diff.mean(axis=(0, 1))
        noise = math.sqrt(max(0, (diff * diff).mean() - mu @ mu / 3) / (ref * ref).mean())
        close(100 * noise, reported['noise_pct'])
        close(100 * diff.mean() / ref.mean(), reported['bias_pct'])
        close(max(abs(100 * mu / ref.mean(axis=(0, 1)))), reported['worst_pct'])

    scene = data['scene']
    ref = sum(image(f'ref/256-{seed}.rgb', sha) for seed, sha in zip((233, 9941), scene['refs'])) / 2
    cy = image('cycles/32-17431.rgb', scene['cycles_source'])
    for tag, run in data['results'].items():
        check(cy, ref, run['quality']['cycles'])
        check(image(f'{tag}/post/2.rgb', run['product']), ref, run['quality']['neo'])


def main():
    if not __debug__:
        raise RuntimeError('run without -O')
    old = verify_old()
    studio = read('studio.json')
    logs = list(csv.DictReader((ROOT / 'frames.csv').read_text().splitlines()))
    assert len(logs) == 18 and set(studio) == set(ASSETS)
    assert read('build/frozen.json')['sha'] == FROZEN
    assert read('build/wave.json')['commit'] == CANDIDATE
    assert read('next/red-green.json')['patch'] == read('build/wave.json')['files']
    assert studio['benchmark']['scene']['native_sha'] == read('mini/huge/junk/controls.json')['native_sha']
    assert studio['benchmark']['scene']['camera'] == studio['splash']['scene']['camera']
    assert studio['benchmark']['scene']['media'] == {}
    assert studio['splash']['scene']['media'] == {'Smoke': [13]}
    assert studio['splash']['scene']['stats']['triangles'] - studio['benchmark']['scene']['stats']['triangles'] == 70784
    mini = read('mini/huge/junk/trace/result.json')['result']
    frozen = studio['benchmark']['results']['stock']
    assert mini['archive']['key'].split('-')[1] == frozen['key'].split('-')[1]
    for name, data in studio.items():
        for tag, r in data['results'].items():
            meta, q = r['metadata'], r['quality']
            assert r['source'] == ASSETS[name]
            assert r['exe'] == read('build/' + ('frozen' if tag == 'stock' else tag) + '.json')['exe']
            assert meta['metal_rt'] and meta['cycles_directional']
            assert [meta[k] for k in ['width', 'height', 'seed', 'spp']] == [2160, 1080, 17431, 12]
            assert meta['scattering'] == (name == 'splash')
            assert meta['stages'] == (1 if name == 'benchmark' and tag != 'wave' else 5)
            assert not meta['shared_film'] and meta['sample_group'] == 4
            assert meta['effective_controls'] == mini['effective_controls']
            assert r['peak'] < 27 * 2**30
            warm = r['warm']
            csv_rows = [z for z in logs if z['project'] == name and z['code'] == tag]
            assert len(csv_rows) == len(r['frames']) == 3
            for row, f in zip(csv_rows, r['frames']):
                close(f['main'] + f['resolve'], f['gpu'])
                close(f['host'] + f['io'] + f['post'], f['total'])
                close(float(row['diagnostic_sum_ms']), f['total'])
            for k in ('cy', 'gpu', 'main', 'resolve', 'host', 'io', 'post', 'total'):
                close(median([f[k] for f in r['frames']]), warm[k])
            close(warm['cy'] / warm['total'], warm['stage_ratio'])
            assert q['neo']['noise_pct'] <= q['cycles']['noise_pct']
            assert all(abs(q[k]['bias_pct']) <= 2 and q[k]['worst_pct'] <= 3 for k in ('neo', 'cycles'))
            print(name, tag, 'GPU ms', round(warm['gpu'], 3), 'diagnostic sum ms', round(warm['total'], 3))
        if '--pixels' in sys.argv:
            verify_pixels(name, data)
    a, b = studio['splash']['results'], studio['benchmark']['results']
    assert a['stock']['product'] == a['wave']['product']
    bridge = [old['r12']['warm_summary'], a['r12']['warm'], a['stock']['warm'], b['stock']['warm'],
              old['mini']['warm_summary']]
    values = [x['stage_ratio'] for x in bridge]
    factors = [x / y for x, y in zip(values, values[1:])]
    close(math.prod(factors), values[0] / values[-1])
    print('Historical ratio factors', [round(x, 5) for x in factors], 'product', round(math.prod(factors), 5))
    print('Verified two archive records and six Studio measurements. No end-to-end speed claim.')


if __name__ == '__main__':
    main()

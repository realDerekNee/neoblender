"""Validate R16 cross receipts using Python 3.9+. --pixels additionally requires NumPy and the Studio RGB files."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
KEYS = ['A1', 'B1', 'B2', 'A2']
A = '556902f7f6995a235da414600b6c153308e971a6'
B = '7591f2f18d721ac425cc82986185c6a7e2f56cb5'


def read(path):
    return json.loads((ROOT / path).read_text())


def pairs(xs, ys):
    assert len(xs) == len(ys), (len(xs), len(ys))
    return zip(xs, ys)


def close(x, y):
    assert math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-11), (x, y)


def verify_pixels(base, data, ref_rows):
    import numpy as np

    w, h = data['shape']

    def load(path, sha):
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                digest.update(chunk)
        assert digest.hexdigest() == sha
        x = np.fromfile(path, '<f4').reshape((h, w, 3)).astype(float)
        assert np.isfinite(x).all()
        return x

    high = [load(base/'ref'/f"256-{r['seed']}.rgb", r['rgb_sha256']) for r in ref_rows]
    ref = (high[0]+high[1])/2
    assert hashlib.sha256(ref).hexdigest() == data['reference']
    mean = ref.mean(axis=(0, 1))

    def check(x, s):
        d = x-ref
        offset = d.mean(axis=(0, 1))
        noise = np.sqrt(max(0., np.mean(d*d) - (offset@offset)/3) / np.mean(ref*ref))
        close(s['noise_pct'], 100*noise)
        close(s['bias_pct'], 100*d.mean()/ref.mean())
        close(s['worst_pct'], max(abs(100*offset/mean)))
        for a, b in pairs(s['rgb_pct'], 100*offset/mean):
            close(a, b)

    c = data['cycles']
    check(load(base/'cycles/32-17431.rgb', c['sha']), c['scores'])
    tested = set()
    for k, t in data['tags'].items():
        for i, sha in enumerate(t['sha']):
            film = base/k/'post'/f'{i}.rgb'
            if not film.exists():
                film = base/k/'post/2.rgb'
            x = load(film, sha)
            if sha not in tested:
                check(x, data['paths'][sha]['scores'])
                tested.add(sha)
    assert tested == set(data['paths'])


def verify(name, pixels):
    base = ROOT/name
    d = read(base/'analysis.json')
    assert d['keys'] == KEYS
    q = read(base/'cycles/result.json')['result']
    high = read(base/'ref/result.json')['result']
    route = read(base/'route/mode.json')
    archived = read('routes.json')['entries']['junk' if name == 'benchmark' else name]
    assert route['features'] == archived['features']
    assert route['sha'] == archived['source']
    assert route['mode'] == archived['backend'] == 'instanced'
    st = q['transport']
    assert st == high['transport']
    for folder, expected in [('cycles', [(32,17431)]*3), ('ref', [(256,233),(256,9941)]),
                             ('observer', [(32,17431)])]:
        receipt = read(base/folder/'seed.json')
        assert receipt['scene'] == st['scene'] and receipt['frame'] == st['frame']
        assert receipt['actual'] == [[spp,seed,st['frame']] for spp,seed in expected]
    assert st['backend'] == 'GPU' and st['rt'] == 'ON' and 'M5 Max' in st['devices'][0]
    assert st['res'] == d['shape'] and q['persistent']
    assert not st['use_denoising'] and not st['use_adaptive_sampling']
    assert [(r['spp'], r['seed']) for r in high['rows']] == [(256,233),(256,9941)]
    assert len({r['rgb_sha256'] for r in high['rows']}) == 2
    c, = q['rows']
    assert (c['spp'], c['seed']) == (32,17431) and len(c['ms']) == 3
    assert c['ms'] == d['cycles']['ms'] and c['rgb_sha256'] == d['cycles']['sha']
    close(median(c['ms'][1:]), d['cycles']['hot_ms'])
    m = read(base/'observer/result.json')['result']
    assert m['transport'] == st and m['metal'] > 0 and m['build_queries'][4:6] == [0,0]
    assert (m['rows'][0]['spp'], m['rows'][0]['seed']) == (32,17431)
    cy = d['cycles']['scores']
    end = -1
    pids = set()
    scene = read(base/'controls.json')
    for k in KEYS:
        req = read(base/k/'request.json')
        pids.add(req['lease'])
        lock = LEASES[req['lease']]
        assert lock['start'] <= req['start'] <= lock['start']+lock['seconds']
        assert req['flags']['NB_BENCH_STOP_ON_RESET']=='1'
        assert req['sha'] == read(k[0]+'.json')['sha']
        assert req['command'][2:] == ['12','17431','3','trial']
        assert req['job']['pose'] == scene['camera'][:4]
        assert req['job']['compositor'] == 'project'
        raw = read(base/k/'measure.json')
        n, post = raw['trace'], raw['post']
        t = d['tags'][k]
        assert raw['version'] == k[0] and raw['wall_ms'] == t['ms']
        assert n['spp'] == 12 and n['seed'] == 17431 and n['metal_rt']
        assert n['cycles_directional'] and not n['scattering']
        assert n['archive']['status'] == ('empty' if k[1]=='1' else 'hit')
        assert not n['archive']['fallback']
        for actual, expected in pairs(n['effective_controls'], scene['expected']):
            for x,y in pairs(actual, expected):
                assert math.isclose(x,y,rel_tol=1.e-6,abs_tol=1.e-7)
        assert n['device'] == 'Apple M5 Max' and n['sample_group'] == 4
        assert n['stages'] == (5 if name == 'benchmark' and k[0]=='B' else 1)
        assert [n['width'], n['height']] == st['res']
        assert all(not u['meshes'] and not u['moved'] and not u['intervals'] for u in n['frame_updates'])
        assert t['metal'] == n['metal'] and t['trace_ms'] == n['trace_ms']
        assert q['configured'] == q['project_device'] == post['configured']
        assert [r['sha'] for r in post['rows']] == t['sha']
        assert len(raw['wall_ns']) == len(t['sha']) == 3
        for i, (j, s, e) in enumerate(raw['wall_ns']):
            assert i == j and end < s < e and t['ms'][i] > n['trace_ms'][i] > 0
            close(t['ms'][i], (e-s)/1e6)
            end = e
    assert len(pids) == 1 and pids <= LEASES.keys()
    for v in 'AB':
        rec = d['versions'][v]
        groups = [d['tags'][k] for k in KEYS if k.startswith(v)]
        ms = [x for row in groups for x in row['ms'][1:]]
        assert len(ms) == 4 and ms == rec['wall_ms']
        close(median(ms), rec['hot_ms'])
        assert max(t['metal'] for t in groups) == rec['metal']
        hashes = {h for t in groups for h in t['sha'][1:]}
        assert sorted(hashes) == rec['hashes']
        vals = [d['paths'][h]['scores'] for h in hashes]
        for metric, worst in rec['worst'].items():
            close(worst, max(abs(r[metric]) for r in vals))
        assert all(r['noise_pct'] <= cy['noise_pct'] for r in vals)
        assert all(abs(r['bias_pct']) <= 2 and r['worst_pct'] <= 3 for r in vals+[cy])
        assert rec['passes']
    a,b = [d['versions'][v] for v in 'AB']
    delta = d['delta']
    close(delta['hot_pct'], 100*(b['hot_ms']/a['hot_ms']-1))
    close(delta['metal_mib'], (b['metal']-a['metal'])/2**20)
    close(delta['metal_pct'], 100*(b['metal']/a['metal']-1))
    for k in a['worst']:
        close(delta[k+'_pt'], b['worst'][k]-a['worst'][k])
    if name == 'spring':
        assert len(d['paths']) == 1 and a['metal'] == b['metal']
    else:
        assert all(d['tags']['B'+i]['metal'] > d['tags']['A'+i]['metal'] for i in '12')
        close(delta['metal_mib'], 640.75)
    if pixels:
        verify_pixels(base, d, high['rows'])
    print(name, 'verified', delta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pixels', action='store_true')
    options = parser.parse_args()
    assert read('A.json')['head'] == A and read('B.json')['head'] == B
    routes = read('routes.json')['entries']
    assert len(routes)==10
    assert {k for k,v in routes.items() if v['backend']=='instanced'} == {'spring','junk'}
    LEASES = {r['pid']:r for r in map(json.loads,(ROOT/'leases.jsonl').read_text().splitlines())
              if r['status']=='ok' and r['held']}
    for scene in ['spring','benchmark']:
        verify(scene, options.pixels)

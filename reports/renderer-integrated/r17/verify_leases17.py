"""Cross-check the archived R17 recoveries, output owners and test ledgers. No render or write."""
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent


def check(ok, description):
    if not ok:
        raise ValueError(description)


def load(name):
    return json.loads((ROOT / name).read_text())


def rows(name):
    with (ROOT / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def verify():
    ledger = rows('leases.csv')
    events = rows('incidents.csv')
    check([z['label'] for z in ledger] == [z['label'] for z in events], 'incomplete dispositions')
    by_label = {x['label']: x for x in ledger}
    check(len(by_label) == len(ledger), 'duplicate lease')
    last = 0
    safe = {}
    for z, evt in zip(ledger, events):
        start, end, requested = [int(z[k]) for k in ('start', 'end', 'request')]
        check(last <= requested <= start <= end and end - start <= 570, z['label'])
        last = end
        check((end - start, start - requested) == (int(z['lease_s']), int(z['wait_s'])), 'clock')
        for a, b in [('owner', 'owner'), ('exit', 'status'), ('lease_s', 'seconds'), ('wait_s', 'wait')]:
            check(z[a] == evt[b], z['label'] + ' ' + a)
        check(len(evt['log_sha']) == 64 and evt['disposition'], 'missing incident evidence')
        if z['exit'] == '0':
            check(z['owner'] and z['owner'] not in safe, 'ambiguous completed owner')
            safe[z['owner']] = z['label']
    for f in ('paired.json', 'r1pairs.json'):
        for z in load(f):
            check(safe.get(z['owner']) == z['label'], 'tainted record ' + z['label'])
    for f in ('products.csv', 'projects.csv', 'fallback.csv', 'elements.csv', 'r1ab.csv'):
        for z in rows(f):
            check(z['owner'] in safe, 'tainted table ' + f)
    logs = {sha256(p.read_bytes()).hexdigest(): p for p in ROOT.glob('*-recovery.log')}
    recoveries = load('recovery-index.json')
    for x in recoveries:
        lease = by_label[x['label']]
        check(x['eligible'] is False and x['owner'] == lease['owner'] and x['owner'] not in safe, 'recovery scored')
        check(lease['exit'] != '0', 'recovery lease accepted')
        log = logs[x['source_sha']].read_text()
        line = x['system']
        check(line in log.splitlines() and f"{x['process']}[{x['pid']}:" in line, 'lost attribution')
        t = datetime.fromisoformat(line[:23]).replace(tzinfo=ZoneInfo('America/Los_Angeles'))
        check(t == datetime.fromisoformat(x['taipei']), 'time zone')
        check(int(lease['start']) <= t.timestamp() < int(lease['end']) + 1, 'outside lease')
        if x['kind'] == 'victim-only':
            check('victim of GPU' in line and 'Caused GPU Hang' not in log and 'Interactivity' not in log, 'unproved cause')
        else:
            check({'hang': 'Caused GPU Hang', 'interactivity': 'Interactivity'}[x['kind']] in line, 'event class')
    chart = load('perfume-window.json')
    verdict = load('perfume-review.json')
    paired = [x for x in load('r1pairs.json') if x['label'] == 'perfumeSafe']
    check(len(paired) == 3 and chart['scale'] == 2 and chart['bounds'] == [490, 224, 790, 720], 'inspection window')
    check(set(chart['pairs']) == set(verdict['decisions']) == {'365', '2027', '7919'}, 'inspection seeds')
    check(safe[chart['owner']] == 'perfumeSafe' == ledger[-1]['label'], 'last single ticket')
    for z in paired:
        seed = str(z['seed'])
        img = ROOT / f'perfume-pair-{seed}.png'
        d = verdict['decisions'][seed]
        check(verdict['owner'] == chart['owner'] == z['owner'] and verdict['tree'] == z['tree'], 'inspection tree')
        check(d['sha'] == chart['pairs'][seed]['sha'] == sha256(img.read_bytes()).hexdigest(), 'inspection digest')
        check(d['comment'] and d['dark'] and d['right'] and not d['reflection'], 'reflection disposition')
    check(verdict['visual'] is False and verdict['ratio'] is None and not verdict['showcase'], 'visual override')
    check(all(z['ratio'] is None for z in load('r1totals.json') if z['scene'] == 'perfume_glass'), 'unapproved score')
    check(sha256((ROOT / 'lazy-still.patch').read_bytes()).hexdigest() == load('lazy-tree.json')['hash'], 'patch changed')
    for f, count in [('physics17.csv', 40), ('r1-physics.csv', 24), ('lazy-physics.csv', 24)]:
        tests = rows(f)
        check(len(tests) == count, 'incomplete group set ' + f)
        seen = set()
        for z in tests:
            group = z.get('suite', z.get('group'))
            tier = z.get('tier', z.get('profile'))
            key = (z['tree'], z['device'], tier, group)
            n = int(z.get('count', z.get('n')))
            check(key not in seen and n == {'common': 45, 'needle': 6}[group], 'coverage')
            check(int(z['passed']) == n and not z.get('errors'), 'physics failure')
            seen.add(key)
    print('R17 verified', len(ledger), 'leases,', len(recoveries), 'excluded recoveries, 88 physics groups')


if __name__ == '__main__':
    verify()

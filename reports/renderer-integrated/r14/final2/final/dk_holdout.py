"""DK's R14 decision. Accept the ten already returned outcomes for the holdout order check only."""
import sys, hashlib
from pathlib import Path
sys.path.insert(0, '.integrate/rc15')
import delivery13 as a
import lane13 as l

D = Path(__file__).resolve().parent
FREEZE = '9ef956ac45db03830974ec944cadf104a9fc4a34'
ORIGINAL = '23f4e7b4fda2e8b532e5f88e940a780b2c768c4d1071478bd7c06538a5f5e43b'
BLIND = ('lone-monk','barcelona-pavilion','racing-car','scanlands')
original_completion = a.complete_suite

def internal_finished_for_holdout():
    if not __debug__:
        raise RuntimeError('assertions required')
    assert D == a.DEST.resolve() and len(a.BLIND)==len(BLIND) and set(a.BLIND)==set(BLIND)
    assert a.f.FROZEN == FREEZE == l.head and l.read(D/'registry.json') == a.registry()
    assert a.registry()['blind_spp'] == dict(cycles=32,instanced=12,production=32)
    prefix = b''.join((D/'queue.log').read_bytes().splitlines(keepends=True)[:40])
    assert hashlib.sha256(prefix).hexdigest() == ORIGINAL
    events = a.receipts()
    assert tuple(events) == (a.FIRST+BLIND)[:len(events)] and len(events)>=10
    assert not original_completion()
    assert l.digest(D/'regression.json')=='5c67a7c64d254496bbc6b14ae51f5452c3a37cf5a928f6076c8448583f152392'
    evidence=l.read(D/'regression.json')
    assert evidence['first']=='556902f7f6995a235da414600b6c153308e971a6' and evidence['second']==FREEZE
    assert tuple(row['scene'] for row in evidence['comparisons'])==a.FIRST
    no_score={'perfume_glass','water','volume','film'}
    for row in evidence['comparisons']:
        assert row['certified1']==row['certified2']==str(row['scene'] not in no_score)
    failed={'volume':'98649','film':'99357'}
    for key in a.FIRST:
        ev=events[key]
        if key in failed:
            assert ev['status']==76 and ev['owner']==failed[key] and 'RETURN' in ev and not a.exclusive(key)
        else:
            assert a.exclusive(key)
            if key in a.RENDERERS:
                b=D/'stills'/key
                assert (b/'cycles/record.json').is_file() and list(b.glob('auto*/record.json'))
            elif key in ('water','volume'):
                assert (D/key/'quality.json').is_file()
            else:
                assert (D/'huge'/key/'timed.json').is_file()
    return True

def main(action):
    a.verify()
    internal_finished_for_holdout()
    if action=='check':
        a.checked_now()
        print('DK R14 FREEZE-2: ten returned, including volume and film status 76. The original gate is closed. Holdout order only.')
        return
    if action not in BLIND+('report',):
        raise ValueError(action)
    events=a.receipts()
    if action in BLIND:
        assert tuple(events)==a.FIRST+BLIND[:BLIND.index(action)+1]
        assert set(events[action])=={'REQUEST','TAKE','owner'} and events[action]['owner']==l.owner
        assert not (D/f'lease-{action}.json').exists()
    assert all('RETURN' in v for k,v in events.items() if k!=action)
    # A process-local exception for the arrival order in run() and blind_source().
    # The FIFO, exclusive(), film_progress(), all rendering and scoring functions are unchanged.
    a.complete_suite=internal_finished_for_holdout
    try:
        if action=='report':
            import delivery_report13
            delivery_report13.render()
        else:
            a.run(action)
    finally:
        a.complete_suite=original_completion

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit(64)
    main(sys.argv[1])

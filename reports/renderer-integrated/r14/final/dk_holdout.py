"""DK's R14 decision. Accept the ten already returned outcomes for the holdout order check only."""
import sys, hashlib
from pathlib import Path
sys.path.insert(0, '.integrate/rc14')
import delivery13 as a
import lane13 as l

D = Path(__file__).resolve().parent
FREEZE = '556902f7f6995a235da414600b6c153308e971a6'
ORIGINAL = 'e904e5f152c4f1983ffec5225ea214e2386ce85180acd79a7c2e35354f44d709'
BLIND = ('barcelona-pavilion','lone-monk','racing-car','scanlands')
original_completion = a.complete_suite

def internal_finished_for_holdout():
    if not __debug__:
        raise RuntimeError('assertions required')
    assert D == a.DEST.resolve() and a.BLIND == BLIND
    assert a.f.FROZEN == FREEZE == l.head and l.read(D/'registry.json') == a.registry()
    assert a.registry()['blind_spp'] == dict(cycles=32,instanced=12,production=32)
    prefix = b''.join((D/'queue.log').read_bytes().splitlines(keepends=True)[:40])
    assert hashlib.sha256(prefix).hexdigest() == ORIGINAL
    events = a.receipts()
    assert tuple(events) == (a.FIRST+BLIND)[:len(events)] and len(events)>=10
    assert not original_completion()
    assert l.digest(D/'faults.json')=='a11799c28e9a3fe1f860ccb79e741d91db31e6020a60c75d912c2a62696590e8'
    failed = l.read(D/'faults.json')['failed']
    assert set(failed)=={'perfume_glass','film'}
    for key in a.FIRST:
        ev=events[key]
        if key in failed:
            f=failed[key]
            assert ev['status']==76 and ev['owner']==f['pid'] and 'RETURN' in ev
            assert 'kIOGPUCommandBufferCallbackErrorHang' in (D/f['log']).read_text()
            assert not a.exclusive(key) and f['ratio'] is None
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
        print('DK R14: ten returned, including perfume and film status 76. The original gate is closed. Holdout order only.')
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

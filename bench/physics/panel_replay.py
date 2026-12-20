"""Replay the multi-panel regression on Metal. Never time or rank known cases."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from blind import canonical, load, put, verify
from blind_score import failures, frame_metrics
from holdout import batch, build, collect, FLAGS, run, work


def protocol(source, receipt):
    p, pack = verify(source, receipt)
    if p['tier'] != 'full' or p['profile'] != 'product' or p['families'][2] != 'spectrum':
        raise ValueError('Expected a full product draw with f02 = spectrum')
    return p, pack


def prepare(dst, revision, receipt):
    dst.mkdir(parents=True, exist_ok=False)
    binary = 'panel-' + hashlib.sha256(str(dst.resolve()).encode()).hexdigest()[:16]
    work.mkdir(exist_ok=True)
    with (work/'accept.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        mode = build(binary, revision=revision)
        put(dst/'build.json', dict(binary=binary, adapter=mode, draw=receipt,
                                  revision=(work/(binary+'.sha')).read_text().strip(),
                                  probe_sha256=hashlib.sha256((work/binary).read_bytes()).hexdigest()))


def validate(record, receipt):
    if (record['draw'] != receipt or not re.fullmatch(r'[0-9a-f]{40}', record['revision'])
            or not re.fullmatch(r'[0-9a-f]{64}', record['probe_sha256'])
            or not re.fullmatch(r'[A-Za-z0-9_-]+', record['binary']) or record['binary'] == 'cycles'):
        raise ValueError('Invalid panel probe or different draw')


def render(dst, record, p, pack):
    """Only a command launched directly by the owner of the shared lease can render."""
    lock = Path(os.environ.get('NB_BENCH_LOCK', '/Users/dereknee/Documents/flowith-space/.gpu-bench.lock'))
    name = record['binary']
    if ((work/(name+'.sha')).read_text().strip() != record['revision'] or
            hashlib.sha256((work/name).read_bytes()).hexdigest() != record['probe_sha256']):
        raise ValueError('Probe changed after preparation')
    if any((dst/mode).exists() for mode in ('product','control')):
        raise FileExistsError('Choose a fresh replay directory')
    for mode, group in [('product','target'), ('control','off')]:
        if int(lock.read_text()) != os.getppid():
            raise RuntimeError('Run inside the shared GPU queue')
        run(name, str(dst/mode), settings=FLAGS[mode], custom=batch(pack,p,group,['f02']),
            parent_lease=True)


def compare(images, seeds):
    a, b = [images['reference','cycles',f'f02_{i}'] for i in (0,1)]
    rows = []
    for i, seed in enumerate(seeds):
        key = f'f02_{i}'
        metrics = {}
        for engine in ('cycles','neo'):
            m = frame_metrics(images['target',engine,key], images['off',engine,key], a, b)
            metrics[engine] = m
            m['failed'] = failures(m, metrics['cycles'])
        rows.append(dict(seed=seed, excess=metrics['neo']['nrmse']-metrics['cycles']['nrmse'],
                         **metrics))
    return rows


def score(source, dst, receipt, record):
    validate(record, receipt)
    p, pack = protocol(source, receipt)
    # Reuse the frozen device, revision, settings, seed and sample checks. No writes to the draw.
    paired = dict(p, candidates={'neo':record['revision']})
    work.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=work.resolve()) as td:
        view = Path(td)/'renders'/'f02'
        view.mkdir(parents=True)
        original = source.resolve()/'renders'/'f02'
        (view/'reference').symlink_to(original/'reference', target_is_directory=True)
        for group, mode in [('target','product'), ('off','control')]:
            (view/group).mkdir()
            (view/group/'cycles').symlink_to(original/group/'cycles', target_is_directory=True)
            name = record['binary']
            (view/group/name).symlink_to(dst.resolve()/mode/name, target_is_directory=True)
        images, _, _ = collect(Path(td), paired, pack, {'neo':record}, 'f02')
    rows = compare(images, pack['seeds'])
    passed = all(not row[engine]['failed'] for row in rows for engine in ('neo','cycles'))
    return dict(build=record, rows=rows, passed=passed, speedup=None, reason='known-regression')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['prepare','render','score'])
    cli.add_argument('source', type=Path, help='Original sealed directory')
    cli.add_argument('receipt', help='Original scene digest')
    cli.add_argument('output', type=Path)
    cli.add_argument('--revision', help='Required for prepare')
    args = cli.parse_args()
    d = args.output.resolve()
    p, pack = protocol(args.source, args.receipt)
    if args.action == 'prepare':
        if not args.revision:
            cli.error('prepare requires --revision')
        prepare(d,args.revision,args.receipt)
        return 0
    record = load(d/'build.json')
    validate(record,args.receipt)
    if args.action == 'render':
        render(d,record,p,pack)
        return 0
    report = score(args.source,d,args.receipt,record)
    path = d/'replay.json'
    if path.exists():
        if canonical(load(path)) != canonical(report):
            raise ValueError('Saved result disagrees with raw films')
    else:
        put(path,report)
    print(json.dumps(report,allow_nan=False,indent=2))
    return int(not report['passed'])


if __name__ == '__main__':
    raise SystemExit(main())

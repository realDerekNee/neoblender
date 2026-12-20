"""Recheck one post-draw engine without changing the sealed roster or awarding a speedup."""
import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from blind import canonical, load, put, verify
from blind_score import failures, frame_metrics, throughput
from holdout import collect, groups, work
from holdout_report import write_tables


def validate(p, receipt, registration, builds):
    if p['tier'] != 'full' or receipt != registration['draw']:
        raise ValueError('Expected a matching full draw')
    ref = registration['ref']
    if ref in p['candidates'] or ref == 'cycles' or set(builds) != {ref}:
        raise ValueError('Need exactly one new candidate')
    rec = builds[ref]
    if (registration['revision'] != rec['revision']
            or not re.fullmatch('[a-f0-9]{40}', rec['revision'])
            or not re.fullmatch('[a-f0-9]{64}', rec['probe_sha256'])
            or not re.fullmatch('[A-Za-z0-9_-]+', rec['binary'])
            or rec['binary'] == 'cycles'):
        raise ValueError('Invalid supplemental binary record')
    return ref


def paired_frame(source, extra, p, pack, builds, frame, platform=None):
    """Link original Cycles controls and separate Neo output in a disposable read view."""
    timed = extra/'renders'/frame
    if not (timed/'complete').is_file():
        raise ValueError(f'Incomplete supplemental measurement for {frame}')
    original = source/'renders'/frame
    with TemporaryDirectory(dir=work.resolve()) as tmp:
        root = Path(tmp)
        view = root/'renders'/frame
        view.mkdir(parents=True)
        (view/'reference').symlink_to(original/'reference', target_is_directory=True)
        for group in groups(p):
            out = view/group
            out.mkdir()
            (out/'cycles').symlink_to(original/group/'cycles', target_is_directory=True)
            for record in builds.values():
                name = record['binary']
                (out/name).symlink_to(timed/group/name, target_is_directory=True)
        return collect(root, p, pack, builds, frame, platform)


def supplemental_score(source, extra, receipt):
    source, extra = source.resolve(), extra.resolve()
    p, pack = verify(source, receipt)
    builds = load(extra/'builds.json')
    ref = validate(p, receipt, load(extra/'registration.json'), builds)
    rev = builds[ref]['revision']
    paired = dict(p, candidates={ref: rev})
    rows, prev, platform = [], {}, None
    off = 'off' if 'off' in groups(p) else 'target'
    for i, frame in enumerate(pack['frames']):
        images, times, platform = paired_frame(source, extra, paired, pack, builds, frame, platform)
        a, b = [images['reference', 'cycles', f'{frame}_{j}'] for j in (0, 1)]
        for trial in range(p['budget']['trials']):
            name = f'{frame}_{trial}'
            metrics = {}
            for who in ('cycles', ref):
                film = images['target', who, name]
                old = prev.get((who, trial)) if p['families'][i] in ('motion-1', 'motion-2') else None
                m = frame_metrics(film, images[off, who, name], a, b, old)
                m['seconds'] = times['target', who, name]
                metrics[who] = m
                m['failed'] = failures(m, metrics['cycles'])
                if p['families'][i].startswith('motion-'):
                    prev[who, trial] = (film, (a+b)/2)
            rows.append(dict(frame=i, trial=trial, neo=metrics[ref], cycles=metrics['cycles']))
    status = throughput(rows, p)
    status.update(quality_passed=status['eligible'], eligible=False, speedup=None, reason='post-draw')
    version, devices = platform
    result = dict(revision=rev, draw=receipt, rows=rows, blender=version,
                  cycles_devices=list(devices), **status)
    return p, pack, {ref: result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('extra', type=Path)
    parser.add_argument('digest')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    protocol, scenes, results = supplemental_score(args.source, args.extra, args.digest)
    path = args.out/'supplement.json'
    args.out.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        put(path, results)
    if canonical(results) != canonical(load(path)):
        raise ValueError('Supplemental evidence changed')
    write_tables(args.out, protocol, scenes, results)
    for branch, measurement in results.items():
        print(branch, 'post-draw, quality passed', measurement['quality_passed'])
    raise SystemExit(int(any(not m['quality_passed'] for m in results.values())))

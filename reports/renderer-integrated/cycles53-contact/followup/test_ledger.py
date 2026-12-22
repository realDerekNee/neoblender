"""Join old and new libtest records by exact name; fail closed on repeats and missing cases."""
import argparse
import csv
import hashlib
from pathlib import Path
import re


def listed(path):
    return {s[:-6] for s in path.read_text().splitlines() if s.endswith(': test')}


def read_log(path):
    txt = path.read_text(errors='replace')
    checks = re.findall(r'^test (\S+) \.\.\. (ok|FAILED|ignored)$', txt, re.M)
    summary = re.findall(r'^test result: \S+ (\d+) passed; (\d+) failed; (\d+) ignored;', txt, re.M)
    assert len(summary) == 1 and all(sum(v == s for _, v in checks) == int(n)
                                     for n, s in zip(summary[0], ('ok','FAILED','ignored'))), path
    assert not re.search(r'(?:no GPU path tracer|skipping GPU|GPU Hang|device lost|kIOGPU)',txt,re.I)
    assert checks and len(checks) == len(dict(checks))
    return dict(checks)


def main(args):
    run = args.run
    all_cases, opt = listed(run/'all'), listed(run/'ign')
    old = read_log(run.parent/'tests-host-candidate-neoblender_render.log')
    tests = set((run/'rest.txt').read_text().splitlines())
    assert len(old)==132 and set(old.values())=={'ok'} and len(all_cases)==560
    assert all_cases - set(old) == tests and len(tests)==428
    assert opt <= tests and len(opt) == 63
    rows = {}
    for part in [run/'host', *args.tickets]:
        for log in sorted(part.glob('*.log')):
            result = read_log(log)
            digest = hashlib.sha256(log.read_bytes()).hexdigest()
            for name, state in result.items():
                assert name in tests and name not in rows, name
                rows[name] = (name, name in opt, part.name, log.stem, state, digest)
    if not args.tickets:
        assert tests - rows.keys() == set((run/'gpu-pending').read_text().splitlines())
        print(len(rows),'offline cases recorded,',len(tests)-len(rows),'still to run')
        return
    assert set(rows)==tests, sorted(tests-rows.keys())
    with args.out.open('w',newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['name','explicit_opt_in','run','group','status','log_sha256'])
        w.writerows(rows[k] for k in sorted(rows))
    for part in sorted({r[2] for r in rows.values()}):
        print(part, sum(r[2]==part and r[4]=='ok' for r in rows.values()),'/',sum(r[2]==part for r in rows.values()))
    print("non-passes", [v[0] for v in rows.values() if v[4]!='ok'])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('tickets', nargs='*', type=Path)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())

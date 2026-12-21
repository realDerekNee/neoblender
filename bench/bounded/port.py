"""Produce one ready-to-apply patch on an archived integrated tree.

All reconstruction uses a temporary index. No checkout, ref updates, working
tree edits or renderer invocation. The destination must be a new file.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess as sp
import tempfile

ARCHIVE = 'ad730ab0e7553402207cec770766c189b6bcb8ac:reports/renderer-integrated/r21/'
BASE = 'f1ebbe92d113f7de7e6a9aecde98fb8a66a82620'
R22 = '120fbf53860a0c48f964619dea13a8543343a9ca'
R22_BANDS = ('0a97421f8de8dd406730a8d467f9115502017967',
             '71d13697714671f4e2b59bf6686aa6f4369a3a97')
MODULE = 'crates/neoblender-render/src/metal_budget.rs'
HERE = Path(__file__).resolve().parent


def build(index, stage):
    env = dict(os.environ, GIT_INDEX_FILE=str(index))

    def git(*args, data=None):
        return sp.check_output(['git', '-c', 'core.sparseCheckout=false', *args], input=data, env=env)

    if stage == 'r22':
        # R22 committed the previous experimental sources. Use the two
        # scheduler-only commits in its own ancestry, even in a partial
        # clone without the R21 diagnostics or historical reports.
        before = R22
        git('read-tree', before)
        for rev in R22_BANDS:
            patch = git('diff', '--no-ext-diff', rev+'^', rev, '--',
                        'crates/neoblender-render/src/huge/instanced.rs',
                        'crates/neoblender-render/src/huge/instanced/bands.rs')
            git('apply', '--cached', '-R', '-', data=patch)
    else:
        def read(path):
            return git('show', ARCHIVE + path)

        trees = {r['name']: r['tree'] for r in csv.DictReader(read('stages.csv').decode().splitlines())}
        stages = {'prior': ('base', None)}
        for name, parent, tree, digest in csv.reader(read('local.csv').decode().splitlines()):
            if trees[name] != tree:
                raise ValueError('stage identity mismatch')
            stages[name] = parent, digest

        order = []
        name = stage
        while name != 'base':
            order.append(name)
            name = stages[name][0]
        git('read-tree', BASE)
        parts = {}
        for name in reversed(order):
            patch = read('series/' + name + ('-overlay' if name == 'prior' else '') + '.patch')
            digest = stages[name][1]
            if digest and hashlib.sha256(patch).hexdigest() != digest:
                raise ValueError('patch mismatch ' + name)
            parts[name] = patch
            git('apply', '--whitespace=nowarn', '--cached', '-', data=patch)
            if git('write-tree', '--missing-ok').decode().strip() != trees[name]:
                raise ValueError('tree mismatch ' + name)

        # The two R21 scheduler changes are superseded *together* with their
        # R20 base. The shared Bands covers row lookahead and packed restarts.
        # Leave all unrelated changes (including camera depth) in place.
        for name in ['hard1dc7db', 'hard82ae56']:
            if name in parts:
                git('apply', '--cached', '-R', '-', data=parts[name])
        before = trees[stage]
    git('apply', '--cached', '-', data=(HERE / 'r20.patch').read_bytes())
    blob = git('hash-object', '-w', str(HERE.parents[1] / MODULE)).decode().strip()
    git('update-index', '--add', '--cacheinfo', '100644', blob, MODULE)
    after = git('write-tree', '--missing-ok').decode().strip()
    print(stage, before, '->', after)
    return git('diff', '--cached', '--no-ext-diff', '--full-index', before, '--', 'crates')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--stage', default='candidate', choices=['prior', 'candidate', 'hard7d92a8', 'r22'])
    args = p.parse_args()
    target = Path('target').resolve()
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as d:
        patch = build(Path(d) / 'index', args.stage)
    with args.output.open('xb') as f:
        f.write(patch)

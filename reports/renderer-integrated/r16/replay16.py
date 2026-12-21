"""Rebuild the 15 isolated source trees in this repository without checking them out."""
import csv, hashlib, os, pathlib, subprocess, tempfile

here = pathlib.Path(__file__).resolve().parent

def git(*args, env=None):
    return subprocess.check_output(['git', *args], env=env, text=True).strip()

def rows(file):
    with (here / file).open() as stream:
        return list(csv.DictReader(stream))

def main():
    if not __debug__:
        raise SystemExit('Python assertions are required')
    base, *stages = rows('stages.csv')
    assert base['name'] == 'base'
    trees = {'base': git('rev-parse', base['source'] + '^{tree}')}
    assert trees['base'] == base['tree']
    folder = pathlib.Path(git('rev-parse','--show-toplevel')) / '.integrate'
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix='r16-replay-') as stage:
        env = dict(os.environ, GIT_INDEX_FILE=str(pathlib.Path(stage) / 'index'))
        for a, b in zip(stages, rows('series.csv'), strict=True):
            name = a['name']
            assert name not in trees and name == b['to']
            patch = here / 'series' / b['patch']
            assert patch.parent == here / 'series'
            assert hashlib.sha256(patch.read_bytes()).hexdigest() == b['sha256']
            git('read-tree', trees[b['from']], env=env)
            git('apply', '--cached', '--whitespace=nowarn', str(patch), env=env)
            trees[name] = git('write-tree', env=env)
            assert a['tree'] == trees[name] == b['expected_tree'], name
        assert name == 'coverage' and len(trees) == 16
        git('apply','--check','--cached', str(here / 'coverage-test.patch'),env=env)
        print('PASS 15/15 source trees and coverage QA patch. Normal index and workspace untouched.')

if __name__ == '__main__':
    main()

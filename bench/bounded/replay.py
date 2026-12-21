"""Materialize just the audited R20 candidate sources, without checking out another branch."""
import argparse
import csv
import hashlib
import os
import shutil
import subprocess as sp
from pathlib import Path

def git(*args):
    return sp.check_output(['git', *args])

def read(path):
    return git('show', '0fef68d8:reports/renderer-integrated/r20/' + path)

def replay(dst):
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    assert not any(dst.iterdir())
    base = read('base.txt').decode().strip()
    for row in git('ls-tree','-r',base,'crates','bench','Cargo.toml','Cargo.lock').decode().splitlines():
        mode, _, blob, path = row.split(maxsplit=3)
        file = dst/path
        file.parent.mkdir(exist_ok=True,parents=True)
        src = Path(path)
        data = src.read_bytes() if src.is_file() else b''
        if hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()!=blob:
            data = git('cat-file','blob',blob)
        file.write_bytes(data)
        if mode=='100755':
            file.chmod(0o755)
        else:
            assert mode=='100644'
    lineage = {k:(parent,digest) for k,parent,_,digest in csv.reader(read('local.csv').decode().splitlines())}
    stage = 'candidate'
    steps = []
    while stage in lineage:
        parent, digest = lineage[stage]
        steps.append((stage, digest))
        stage = parent
    steps.append((stage+'-overlay', None))
    for name, digest in reversed(steps):
        patch = read('series/'+name+'.patch')
        assert not digest or hashlib.sha256(patch).hexdigest() == digest
        sp.run(['git','apply','--whitespace=nowarn','--directory='+str(dst),'-'], input=patch, check=True)
    for stage,_,directory,tree in csv.reader(read('replay.csv').decode().splitlines()):
        if stage == 'candidate':
            env = dict(os.environ,GIT_INDEX_FILE=str(dst.absolute()/'verify.index'))
            sp.run(['git','--work-tree='+str(dst.absolute()),'add','-f',directory],env=env,check=True)
            actual = sp.check_output(['git','write-tree','--prefix='+directory+'/'],env=env).decode().strip()
            print(directory,tree,actual)
            assert actual == tree

def apply_scheduler(dst):
    here = Path(__file__).parent
    sp.run(['git', 'apply', '--directory='+str(dst), str(here/'r20.patch')], check=True)
    source = Path('crates/neoblender-render/src/metal_budget.rs')
    shutil.copy2(source, dst/source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='new directory inside target/')
    parser.add_argument('--baseline', action='store_true', help='materialize the unmodified candidate only')
    parser.add_argument('--observe', action='store_true', help='link benchmark-only command recording hooks')
    parser.add_argument('--control', action='store_true', help='add the benchmark-only protected dense wave control')
    args = parser.parse_args()
    if args.control and (args.baseline or not args.observe):
        parser.error('the protected control requires --observe on the patched candidate')
    root = Path.cwd().resolve()
    target = (root/'target').resolve()
    folder = args.destination.resolve()
    if root != target.parent or target not in folder.parents:
        parser.error('use a new directory inside the local target/')
    dest = folder.relative_to(root)
    replay(dest)
    if not args.baseline:
        apply_scheduler(dest)
    if args.observe:
        from instrument import instrument
        instrument(dest)
        if args.control:
            from instrument import protected_control
            protected_control(dest)

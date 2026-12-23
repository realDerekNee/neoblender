"""Build a private integration CLI, keeping the phone scene's Studio DSL and grade.

Run at repo root. This never checks out or writes an existing branch.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--baseline',action='store_true',help='Use unmodified renderer-core f55be81')
args = parser.parse_args()
studio = 'e23eb0c'
base = '710ae9a'  # merge base of Studio and renderer-core
render = Path('crates/neoblender-render/src')
cli = Path('crates/neoblender-cli/src/lib.rs')
Path('target').mkdir(exist_ok=True)
tree = Path(tempfile.mkdtemp(dir='target', prefix='.studio-video-'))


def extract(revision, directory, paths):
    archive = sp.check_output(['git','archive',revision,*paths])
    sp.run(['tar','-xf','-', '-C',directory],input=archive,check=True)


extract(studio,tree,['Cargo.toml','Cargo.lock','crates','SKILL.md','profiles',
                    'interop','neoblender_bridge','blender_bridge'])
src = Path('.')
if args.baseline:
    src = tree/'.baseline'
    src.mkdir()
    extract('f55be81',src,[render,cli])
for path in (src/render).iterdir():
    if path.is_file() and path.name not in {'lib.rs','tonemap.rs','pathtracer.rs'}:
        shutil.copy2(path,tree/render/path.name)
for path in [render/'pathtracer.rs', cli]:
    parent = tree / (path.name+'.base')
    parent.write_bytes(sp.check_output(['git','show',f'{base}:{path}']))
    sp.run(['git','merge-file',tree/path,parent,src/path],check=True)
targets=[('neoblender-cli','--bin','neoblender')]
if not args.baseline:
    example = Path('crates/neoblender-render/examples/video_frames.rs')
    shutil.copy2(example,tree/example)
    targets.append(('neoblender-render','--example','video_frames'))
os.environ['CARGO_TARGET_DIR']=str(tree.resolve()/'target')
for package, kind, name in targets:
    sp.run(['cargo','build','--offline','--release','-j','3','-p',package,kind,name],cwd=tree,check=True)
print(tree.resolve()/'target/release')

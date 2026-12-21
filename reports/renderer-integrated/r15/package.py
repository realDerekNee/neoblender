"""Publish only compact R15 evidence. All paths are relative to this worktree."""
from pathlib import Path
import hashlib,json,subprocess,sys
src=Path(__file__).resolve().parent
dst=Path('reports/renderer-integrated/r15')
assert src.name==dst.name=='r15' and dst.is_dir() and not dst.is_symlink()
assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='explore/renderer-integrated'
assert (src/'freeze.txt').read_text().strip()==(src/'revision.txt').read_text().strip()==subprocess.check_output(['git','rev-parse','730e21b4'],text=True).strip()
def save(p):
    name=p.relative_to(src)
    assert name.parts[0] not in ['references','target','cache','final2','replay'] and not p.is_symlink()
    out=dst/name
    assert dst.resolve() in out.resolve().parents
    data=p.read_bytes()
    if p.suffix in ('.log','.csv','.txt','.md','.ok','.py','.json'):
        text=data.decode('utf-8',errors='replace')
        # Machine records are kept verbatim except for whitespace at line ends.
        if p.suffix in ('.log','.csv','.ok'):
            text='\n'.join(line.rstrip() for line in text.splitlines()).rstrip()
            data=(text+'\n').encode() if text else b''
        assert ('BEGIN OPENSSH'+' PRIVATE KEY') not in text
    assert len(data)<2_700_000,(name,len(data))
    out.parent.mkdir(parents=True,exist_ok=True)
    if not out.is_file() or out.read_bytes()!=data:out.write_bytes(data)
for p in src.iterdir():
    if p.is_file() and p.name!='cache-copies.json' and p.suffix in ('.log','.py','.sh','.md','.txt','.csv','.json','.sha256'):save(p)
for p in (src/'post-r10').iterdir():
    if p.is_file() and p.suffix in ('.csv','.json','.log','.txt','.ok'):save(p)
save(src/'v13/source.json')

def evidence(folder,include=None):
    for p in folder.rglob('*'):
        if not p.is_file() or p.is_symlink() or p.name in {'results.json'}:continue
        if include and p.relative_to(folder).parts[0] not in include:continue
        if p==src/'final/volume/scene.json':
            assert hashlib.sha256(p.read_bytes()).hexdigest()==(src/'volume-input.sha256').read_text().split()[0]
            continue
        if p.suffix in ('.csv','.json','.py','.md','.log','.txt','.sha256','.rs','.sh','.patch') or p.suffix=='.png' and p.parent.name=='review':save(p)

if '--stills' in sys.argv:
    evidence(src/'final',{'stills','review','bottle','huge','controls.csv','products.csv','projects.csv','repeats.csv','paired-png.csv','certified.csv','budget.csv','previous.csv','perfume-complete.csv','product-png.csv','phone_dark-trials.csv','perfume_glass-trials.csv','speaker_light-trials.csv','monster-trials.csv','classroom-trials.csv','junk-trials.csv','registry.json','compare_runs.py','product_rows.py','glass_spread.py','projects.py','reconcile.py','region_diagnostic.py'})

if '--complete' in sys.argv:
    subprocess.run([sys.executable,'-B',src/'verify-queue.py','--complete'],check=True)
    save(src/'all-tickets.csv')
    save(src/'fifo-evidence.log')
    for folder in ['final','water-fresh','motion','candidate','window','qa-crop','rendercheck','library']:
        if (src/folder).is_dir():evidence(src/folder)
print('Evidence files',len([p for p in dst.rglob('*') if p.is_file()]))

"""Three opt-in regression fixtures with no GPU access. Run outside the FIFO."""
from pathlib import Path
import os, sys, subprocess as sp, json
out=Path('../../neoblender-renderer/integrated/r11/post-r7')
scratch=Path('.integrate/aux-tests7-11').resolve()
scratch.mkdir(exist_ok=True)
assert (out/'revision.txt').read_text().strip()==sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
exe='target/release/deps/neoblender_render-9c81fd1e4ee86814'
def aux(tool,case,name,timeout):
    with (out/(name+'.log')).open('x') as log:
        sp.run([tool,'--ignored',case],stdout=log,stderr=sp.STDOUT,env=dict(os.environ,TMPDIR=str(scratch)),timeout=timeout,check=True)
    print('passed',case,flush=True)
if sys.argv[1]=='network':
    aux('target/release/deps/neoblender_cli-46b5f997683a90da','live_download_of_a_small_public_file','network-test',34)
else:
    p=Path('/tmp/hb_tex_grid.json')
    if not p.exists() and not p.is_symlink() and not Path('.integrate/hb_tex_grid-r7-11.json').exists():
        aux(exe,'dump_tex_grid','dump',10)
        assert not p.is_symlink()
        f=json.loads(p.read_text())
        assert set(f)=={'noise','brushed','rings','bands','checker'} and all(len(x)==96*96 for x in f.values())
        p.rename('.integrate/hb_tex_grid-r7-11.json')
    aux(exe,'srgb_u8_table_matches_exact_encode_exhaustive','color',48)

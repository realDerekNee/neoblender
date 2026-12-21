"""Three opt-in regression fixtures with no GPU access. Run outside the FIFO."""
from pathlib import Path
import os, sys, subprocess as sp, json
out=Path('../../neoblender-renderer/integrated/r14/final2')
scratch=Path('.integrate/aux-tests15r16').resolve()
scratch.mkdir(exist_ok=True)
assert (out/'revision.txt').read_text().strip()==sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
exe='/Users/dereknee/Documents/flowith/.worktrees/nb-integrated-r4/.integrate/rc15/build/release/deps/neoblender_render-539e8d8e4209f068'
def aux(tool,case,name,timeout):
    with (out/(name+'.log')).open('x') as log:
        sp.run([tool,'--ignored',case],stdout=log,stderr=sp.STDOUT,env=dict(os.environ,TMPDIR=str(scratch)),timeout=timeout,check=True)
    print('passed',case,flush=True)
if sys.argv[1]=='network':
    aux('/Users/dereknee/Documents/flowith/.worktrees/nb-integrated-r4/.integrate/rc15/build/release/deps/neoblender_cli-48ababf500703213','live_download_of_a_small_public_file','network-test',34)
else:
    p=Path('/tmp/hb_tex_grid.json')
    if not p.exists() and not p.is_symlink() and not Path('.integrate/hb_tex_grid-rc15r16.json').exists():
        aux(exe,'dump_tex_grid','dump',10)
        assert not p.is_symlink()
        f=json.loads(p.read_text())
        assert set(f)=={'noise','brushed','rings','bands','checker'} and all(len(x)==96*96 for x in f.values())
        p.rename('.integrate/hb_tex_grid-rc15r16.json')
    aux(exe,'srgb_u8_table_matches_exact_encode_exhaustive','color',48)

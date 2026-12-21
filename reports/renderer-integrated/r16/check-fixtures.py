"""Only the isolated test changes. Keep the previous and new roulette guards disjoint."""
from pathlib import Path
import subprocess as sp,difflib
root=Path.cwd();w=root/'.integrate/rr16'
r=Path(__file__).resolve().parent
tree=(w/'current').read_text().strip()
src=w/'src'
for folder in ['reports/renderer-core','reports/renderer-caustics','reports/caustics']:
    if (root/folder).is_dir():
        sp.run(['git','diff','--quiet',tree,'HEAD','--',folder],check=True)
        dest=src/folder
        if not dest.exists():dest.symlink_to(root/folder)
        assert dest.resolve()==root/folder
path='bench/integrated/test_integration.py'
source=(root/path).read_text()
assert sp.check_output(['git','show',tree+':'+path]).decode()==source
before='''        self.assertLess(emission, metal.index("if (rr && !survive_surface", emission))'''
after='''        # The transparency split carries shadow-only paths on a copy of
        # the sampler. Neither emission nor termination can run twice.
        guarded = metal.index("if (!shadow_only && !is_zero(cl.emission)", end)
        terminal = metal.index("if (!shadow_only && st.terminate_next) return false", emission)
        roulette = metal.index("if (!shadow_only && rr && !survive_surface(st.tp, s, interval_mass))", terminal)
        fork = metal.index("Sampler light_rng = s;", roulette)
        shadow = metal.index("if (shadow_only && !FC_HAS_VOLUME && rr && !survive_surface(direct_tp, light_rng, interval_mass))", fork)
        self.assertLess(guarded, emission)
        self.assertLess(emission, terminal)
        self.assertLess(terminal, roulette)
        self.assertIn("float3 direct_tp = st.tp;", metal[fork:shadow])
        self.assertLess(shadow, metal.index("next4(light_rng, c.sobol)", fork))
        self.assertNotIn("survive_surface(", metal[end:emission])'''
assert source.count(before)==1
fixed=source.replace(before,after)
assert (src/path).read_text() in (source,fixed)
(src/path).write_text(fixed)
diff=''.join(difflib.unified_diff(source.splitlines(True),fixed.splitlines(True),'a/'+path,'b/'+path))
(r/'coverage-test.patch').write_text(diff.replace('\n \n','\n\n'))

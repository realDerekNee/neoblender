"""Recheck a structural assertion against the proposed PSO cache layout."""
from common17 import *
import difflib,subprocess as sp
path='bench/integrated/test_integration.py'
before=sp.check_output(['git','show',stages['aux']+':'+path]).decode()
old='        self.assertIn("WF_VARIANTS * 4", host)'
new='''        # Now two fog bits are part of each shade group. Verify the address layout,
        # not the former spelling of the outer allocation multiplier.
        self.assertIn("WF_VARIANTS: usize = WF_GROUPS << 10;", host)
        self.assertIn("((source_query as usize) << 5)", host)
        self.assertIn("((shade.cache_group() << 2) | fog_mode as usize) << 2", host)
        self.assertIn("((mesh_volume as usize) << 1) | transport as usize) << 6", host)
        self.assertIn("wf_spec: (0..(WF_VARIANTS * if inline_mode()==0 { 1 } else { 2 }))", host)
        for group in (0, 1, 3):
            slots = {((((group << 2) | fog) << 2 | transport) << 6) | scene
                     for fog in range(4) for transport in range(4) for scene in range(64)}
            self.assertEqual(slots, set(range(group << 10, (group + 1) << 10)))'''
assert before.count(old)==1
after=before.replace(old,new)
target=w/'src'/path
assert target.read_text() in (before,after)
target.write_text(after)
(r/'cache-layout-test.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),'a/'+path,'b/'+path)).replace('\n \n','\n\n'))

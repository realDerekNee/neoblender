from common18 import *
def validate(tag):
    top=r/'evidence/tinyC'
    assert (w/'current').read_text().strip()==stages[tag]
    assert l.read(top/'manifest.json')['rc']==0
    raw=l.read(top/'guide-small.json')
    assert len(raw)==8
    for lvl in ('api','shader'):
        for lanes in (0,4):
            rows=[x for x in raw if x['level']==lvl and x['lanes']==lanes]
            assert [z['bounded'] for z in rows]==[False,True] and len(set(z['digest'] for z in rows))==1
    assert all(x['tree']==l.head and x['program']==l.digest(l.binary) for x in raw)
    for key in ('drainC','hostGuard'):
        assert l.read(r/f'evidence/{key}/manifest.json')['rc']==0
    tests=r/'evidence'
    assert '1 passed; 0 failed' in (tests/'drainC/qa/bounded.log').read_text()
    assert 'bounded_guide_tiles_cover_every_lane_once ... ok' in (tests/'allC/qa/workspace.log').read_text()
    code=(w/'src/crates/neoblender-render/src/metal_pt.rs').read_text()
    for fragment in ('const GUIDE_WORK: u32 = 65_536;', 'var("GUIDE_BOUNDED").as_deref() == Ok("1")', 'passes.submitted_guide(', 'GUIDE_WORK / samples.max(lanes).max(1)'):
        assert fragment in code

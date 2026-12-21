"""New submission limits as an isolated safety variant. The unbounded R1 ticket remains invalid."""
from r1common import *
import re
label,_,key=sys.argv[1:]
assert key=='speaker_light'
raise SystemExit('Archived. A serial emitter trace caused Metal recovery on command 390. No further dispatch.')
space()
start(label)
l.name=key
l.cycap=32
l.saved=l.from_file(l.o,key)
l.ref_path=l.reference(key)
l.ref=l.load(l.ref_path/'common.npy')
l.disp=l.load(l.ref_path/'common.png')
l.base=r/label/'batch'
pick('speedR1')
# Require the explicit serial path up front. No transient-error rerender.
src=ram/'speedR1/src/crates/neoblender-render/src'
guard=(src/'metal_still.rs').read_text()
wf=(src/'metal_pt.rs').read_text()
assert 'var("CORE_PACED").as_deref() == Ok("1")' in guard and 'return render(&Attempt::new(core, true));' in guard
assert '(_, true) => (1, 5, 3)' in guard and 'const TRACE_STOP_MS: f64 = 20.0;' in guard
assert 'attempt.recovering() && (core || neoblender_ir::envvar::var_os("CORE_TRACE_PATHS").is_some())' in wf
ctrl=stock()
def review(folder,z):
    path=folder/(key+'_'+str(z['cap'])+'spp.f32')
    assert l.digest(path)==z['raw'] and z['reference']==ctrl['reference']
    log=(folder/'run.log').read_text()
    a=dict(stage='speedR1',pass_pair=l.passes(z['linear'],ctrl['linear']),emit=log.count('nb: tracking camera-visible emitters'),special=log.count('nb: specialized directional BSDF'))
    if z['tag']!='cycles':
        assert a['emit'] and a['special']==0 and 'NB_STILL_SPECIALIZE' not in z['flags']
        assert z['row']['active'][0][0]==z['flags']['NB_ADAPTIVE_MIN']+16
        tiles=re.findall(r'nb: trace tiles=(\d+) path_cap=(\d+) final_cap=\d+ max_paths=(\d+) max_ms=([\d.]+)',log)
        assert len(tiles)==4 and all(int(n)>0 and int(cap)==131072 and int(size)<=131072 and 0<float(ms)<=20 for n,cap,size,ms in tiles),tiles
        a['tiles']=tiles
    l.write(a,folder/'audit.json')
    retire(path)
    if z['tag']!='cycles' and z['seed']!=365:retire(Path(z['row']['png']))
review(l.base/'cycles',ctrl)
for i,s in enumerate([365,2027,7919,10001,10002,10003]):
    pair=[('fine',32),('focus',16)]
    for tag,n in pair if i%2==0 else pair[::-1]:
        space(730)
        assert l.timeleft()>38
        args=dict(NB_WAVEFRONT=1,NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_ADAPTIVE_MIN=n,NB_ADAPTIVE=.12,
            NB_STILL_EMITTER_COVERAGE=1,NB_CORE_PACED=1,NB_CORE_TRACE_PATHS=131072)
        z=l.neo(tag,192,s,args)
        review(l.base/f'{tag}-192-{s}',z)

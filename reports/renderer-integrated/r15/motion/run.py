"""Run the physics-audit R1 motion exercise. This is not a speed pair against Cycles."""
from pathlib import Path
import sys,subprocess,os
sys.path.insert(0,'.integrate/rr15')
import delivery13 as a, lane13 as l,proof13 as p
root=Path(__file__).resolve().parent
a.checked_now()
a.verify()
assert root==a.MARK/'motion'
assert l.api.LOCK.read_text().strip()==l.owner
assert l.digest(root/'input.json')=='6c3100722fdd654b2ba853f5780cd6b066f6581f956df152a86d70111aeef84a'
subprocess.run(['shasum','-a256','-c',root/'manifest.sha256'],check=True)
l.budget=160
l.eligible=l.eligibility()
if not l.eligible:raise SystemExit(75)
lease=dict(scene='motion',head=l.head,owner=l.owner,exclusive=l.eligible,limit=l.budget)
l.write(lease,root/'lease-motion.json')
binary=Path('.integrate/rr15/test-tools/motion_r1').resolve()
for alias,kind,radius in [('transport','transport',16),('denoise','denoise',16),('transport-zero','transport',0)]:
    l.require_budget(26)
    target=root/alias
    assert not target.exists()
    flags=dict(NB_PHYSICS_REFERENCE=1,PHYS_SPEC=f'{radius},queue1',NB_VIDEO_DENOISE='temporal',NB_VIDEO_RGB=1,NB_ANIM_TRANSPORT_TIMINGS=1,NB_ANIM_TRANSPORT_RIGID=1,MOTION_RENDER=kind)
    job=l.launch(target,[binary,root/'input.json',target],flags)
    req,log=p.verify_job(target,lease)
    assert 'cpu_frames: 0' in log and 'frames_rendered: 17' in log
    if kind=='denoise':
        subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-hwaccel','none','-threads','1','-i',target/'candidate.mp4','-pix_fmt','rgba','-threads','1','-f','rawvideo',target/'candidate.rgba'],check=True)
    sha={}
    for file in ('candidate','reference','still'):
        src=target/(file+'.rgba')
        assert src.stat().st_size==17*192*128*4
        sha[file]=l.digest(src)
    l.write(dict(**lease,**sha,scene_sha=l.digest(root/'input.json'),program=l.digest(binary),radius=radius,mode=kind),target/'receipt.json')

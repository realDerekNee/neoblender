"""V13 only. The Studio movie is a completion witness, not a timed frame or reference."""
import sys,os,subprocess as sp,time,json,csv
from pathlib import Path
sys.path[:0]=['.integrate/film12','bench/integrated']
from locked import ROOT,REPORT,locked,LOCK
from stills import BLENDER,digest
from scene_profile import from_file,flag,require_effective
label=sys.argv[1];sys.argv[1]='r12'
import phone as v, film_parts as parts
o=REPORT/'integrated/r12';src=v.src;out=v.out;cli=v.cli
def left():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    return min(LOCK.stat().st_mtime+548,float(os.environ['INTEGRATED_STOP_AT'])-8)-time.time()
def allowance(n):
    print(time.ctime(),int(left()),'budget',n,flush=True)
    if left()<n:raise SystemExit(74)
head=(o/'revision.txt').read_text().strip()
z=json.loads((src/'source.json').read_text())
assert head==z['head'] and all(digest(Path(f))==h for f,h in z['inputs'].items())
assert digest(src/'film.nb')==digest(REPORT/z['studio'])
assert len(list((REPORT/'round1/film2/neoblender_lineup_v13_1080p_frames').glob('f????.png')))==181
if not (src/'saved-controls.json').exists():
    allowance(59)
    r=locked([BLENDER,'-b','--factory-startup','-Y','-t','4','--python-exit-code','2','-P','.integrate/film12/export.py','--',src],capture_output=True,text=True)
    (src/(label+'-export.log')).write_text(r.stdout+'\n'+r.stderr)
    r.check_returncode()
saved=from_file(src,'film')
assert saved['sha256']==digest(src/'film.blend') and saved['sample_clamp_indirect']==30
def neo_still():
    if (out/'still090.json').exists():return
    allowance(44)
    env=dict(os.environ,NEOBLENDER_DAEMON='0',NB_RENDER_CORE='1',NB_PHYSICS_REFERENCE='0',NB_SCENE_TRANSPORT=flag(saved),NB_WAVEFRONT='1',NB_VIDEO_RGB='1')
    cmd=[cli,'eval',src/'film.nb','--width','1920','--height','1080','--samples','64','--frame','90','--pathtrace',out/'still090.png','--json']
    r=locked(cmd,env=env,capture_output=True,text=True)
    (out/'still090.log').write_text(r.stdout+'\n'+r.stderr);r.check_returncode()
    require_effective(r.stderr,saved)
    j=json.loads(r.stdout); d=j['artifacts'][0]['details']
    assert d['device']=='metal' and d['requested_spp']==64
    j.update(head=head,still=digest(out/'still090.png'),profile=flag(saved))
    (out/'still090.json').write_text(json.dumps(j,indent=2))
def r256(frames):
    todo=[i for i in frames if not (out/f'r256/{i:03d}.png').exists()]
    if not todo:return
    allowance(45)
    v.cycles('r256',todo)
def compare():
    if not (out/'temporal.json').exists() or not (out/'still090.json').exists():return
    v.mid()
    d=json.loads((out/'mid.json').read_text())
    f=out/'cycles96-090.png'
    if not f.exists():f=out/'96/090.png'
    if f.is_file():
        d.update(cycles96=v.psnr(v.rgb(f),v.rgb(v.reference)),control_sha256=digest(f),source=digest(src/'film.blend'),head=head)
        d['point_ok']=d['mid_ok'] and d['temporal']>=d['cycles96']>=max(d['resident'],d['gate'])
        print('same reference',d)
        (out/'mid.json').write_text(json.dumps(d,indent=2))
def fullstill():
    if v.control.exists():return
    allowance(463)
    env=dict(os.environ,NEOBLENDER_DAEMON='0',NB_RENDER_CORE='1',NB_PHYSICS_REFERENCE='0',NB_SCENE_TRANSPORT=flag(saved),NB_WAVEFRONT='1',NB_VIDEO_DENOISE='still',NB_VIDEO_RGB='1')
    cmd=[cli,'eval',src/'film.nb','--width','1920','--height','1080','--samples','64','--mp4-pathtrace','--mp4',v.control,'--json']
    r=locked(cmd,env=env,capture_output=True,text=True)
    (out/'still64.log').write_text(r.stdout+'\n'+r.stderr);r.check_returncode()
    require_effective(r.stderr,saved);row=json.loads(r.stdout)
    d=row['artifacts'][0]['details'];assert d['frames']==181 and d['cpu_frames']==0 and d['gpu']
    row.update(head=head,movie_sha256=digest(v.control),source=digest(src/'film.nb'),profile=flag(saved))
    (out/'still64.json').write_text(json.dumps(row,indent=2))
if label=='film-prepare':raise SystemExit(0)
if label=='film-stills':
    fullstill()
else:
    # Both timed paths use the evaluated V13 clamp of 30, including the common raw reference.
    r256([90,89,91])
    if not (out/'96/090.png').exists():
        allowance(38);v.cycles(96,[89,90,91])
    neo_still()
    if not (out/'temporal.json').exists():
        allowance(166);v.movie()
    compare()
    # Measure the actual 96 spp delivery rather than scale a middle frame.
    for a,b in [parts.PARTS[i] for i in (2,0,1,3)]:
        if (out/(parts.stem(a,b)+'.json')).exists():continue
        est=174
        known=[json.loads(f.read_text()) for f in out.glob('cycles96-*.json')]
        if known:est=max(69,max(q['seconds']/len(q['times']) for q in known)*(b-a)*1.25+22)
        if left()<est or left()<240 and label=='film':break
        print('film segment',a,b,int(left()))
        parts.segment(out,src,a,b)
        if a<=90<b:compare()
    if all((out/(parts.stem(a,b)+'.json')).exists() for a,b in parts.PARTS) and not (out/'cycles96.json').exists():
        allowance(68);parts.join(out)
    if label.startswith('film-ref'):
        for i in range(0,181,5):
            if left()<122:break
            r256(range(i,min(181,i+5)))
if v.control.exists() and (out/'cycles96.json').exists() and len(list((out/'r256').glob('???.png')))==181:
    allowance(45);compare()
    import stability
    stability.main('cycles')
if left()>3:sp.run([sys.executable,'bench/integrated/summary.py','r12'],check=True)

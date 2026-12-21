"""Verify negative evidence on the original Mac mini. Never launch a renderer or look up a held-out asset."""
import json, sys, subprocess
from pathlib import Path
from fractions import Fraction

sys.path.insert(0, '.integrate/rc14')
import delivery13 as a, lane13 as l, proof13 as p

d = Path(__file__).resolve().parent

def inspect_mp4(movie):
    args = ['ffprobe','-v','error','-threads','1','-select_streams','v:0',
            '-show_entries','stream=codec_name,height,width,avg_frame_rate,nb_frames,time_base:frame=best_effort_timestamp',
            '-of','json',str(movie)]
    res = subprocess.run(args, capture_output=True, check=True)
    assert not res.stderr, res.stderr[:200]
    doc = json.loads(res.stdout)
    stream, = doc['streams']
    n = len(doc['frames'])
    assert n > 0 and int(stream['nb_frames']) == n
    assert (stream['width'],stream['height']) == (1920,1080)
    fps = Fraction(stream['avg_frame_rate'])
    assert fps == 30
    pts = [int(r['best_effort_timestamp']) for r in doc['frames']]
    assert all(t * Fraction(stream['time_base']) == i / fps for i,t in enumerate(pts))
    return dict(file=movie.name,sha256=l.digest(movie),codec=stream['codec_name'],decoded=n,
                pts_seconds=[0,float((n-1)/fps)],contiguous_30fps=True,expected=181,accepted=False)

def main():
    assert __debug__ and d == a.DEST.resolve()
    a.verify()
    a.bind()
    events = a.receipts()
    assert all(k in events and 'RETURN' in events[k] for k in a.FIRST)
    failures = {k:events[k] for k in a.FIRST if not a.exclusive(k)}
    assert set(failures) == {'film','perfume_glass'}
    notes = {}
    for name,rel in [('film','film/neo'),('perfume_glass','stills/perfume_glass/auto0.001-512-7919')]:
        ev = failures[name]
        lease = l.read(d/f'lease-{name}.json')
        job = l.read(d/rel/'request.json')
        msg = (d/rel/'run.log').read_text()
        assert ev['status'] == 76 and lease['exclusive'] and job['exclusive_preflight']
        assert lease['head'] == job['head'] == l.head
        assert job['owner'] == lease['owner'] == ev['owner']
        assert l.digest(job['command'][0]) == job['program']
        assert 'DISCARD set() Metal command buffer error' in msg
        assert 'kIOGPUCommandBufferCallbackErrorHang' in msg
        assert job['flags']['NB_RENDER_CORE'] == job['flags']['NB_CORE_TRACE'] == 0
        fault=next(s for s in msg.splitlines() if 'kIOGPUCommandBufferCallbackErrorHang' in s)
        if name=='film':
            frame_error=json.loads(fault)
            assert not frame_error['ok'] and not frame_error['artifacts']
            detail=frame_error['error']['message']
            src=d/'v13'
            nb=src/'film.nb'
            origins=l.read(src/'source.json')
            assert origins['head']==l.head and all(l.digest(k)==v for k,v in origins['inputs'].items())
            assert l.digest(nb)==l.digest(l.report/origins['studio']) and Path(job['command'][2])==nb
            saved=l.from_file(src,'film')
            assert saved['sha256']==l.digest(src/'film.blend')
            assert job['flags']['NB_SCENE_TRANSPORT']==l.flag(saved)
            l.require_effective(msg,saved)
            assert job['flags']['NB_VIDEO_DENOISE']=='temporal'
            assert job['command'][7:9]==['--samples','64']
        else:
            detail=fault.split(' | ')[0]
            assert 'ideal guide' in detail and job['flags']['SEED']==7919
        notes[name]=dict(pid=lease['owner'],receipt_status=ev['status'],exclusive_preflight=True,
            log=rel+'/run.log',request=rel+'/request.json',error=detail,accepted=False,ratio=None)
    mov=d/'film'
    for key in ['export','cycles-000']:
        p.verify_job(mov/key,l.read(d/'lease-film.json'))
    c=l.read(mov/'cycles-000.json')
    assert c['owner']==notes['film']['pid'] and c['spp']==96 and c['device']==['Apple M4 Pro (GPU - 20 cores)']
    assert c['input_sha256']==saved['sha256'] and c['head']==l.head and c['blender']==saved['blender']
    l.check(c['transport'],saved)
    cy=inspect_mp4(Path(c['movie']))
    neo=inspect_mp4(mov/'temporal.mp4')
    assert cy['decoded']==a.film_progress()==8 and neo['decoded']==102
    assert not (mov/'temporal.json').exists() and not list(mov.glob('refs*.json'))
    notes['film'].update(neo=neo,cycles=cy,first_segment_seconds=c['seconds'],
        completed_movie_receipt=False,independent_reference_frames=0,temporal_comparison=None)
    assert not a.complete_suite()
    report=dict(freeze=l.head,all_ten_returned=True,valid_receipts=8,failed=notes,
        complete_suite=False,film_continuation_permitted=a.exclusive('film') and 8<=a.film_progress()<181,
        holdout_eligible_by_frozen_rules=False,internal_ratio=None)
    l.write(report,d/'faults.json')
    print('Verified both failures. Contiguous display frames',cy['decoded'],neo['decoded'],'of 181. Frozen completion gate closed.')
if __name__=='__main__':
    main()

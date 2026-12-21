"""Offline movie diagnostics only. No release decisions, scores, speedups or extra frames."""
import json,sys,subprocess
from fractions import Fraction
from pathlib import Path
sys.path.insert(0,'.integrate/rc15')
import delivery13 as a
import lane13 as l
import proof13 as p

ROOT=Path(__file__).resolve().parent
D=ROOT/'film'
def inspect(movie,n):
    args=['ffprobe','-v','error','-threads','1','-select_streams','v:0','-show_entries',
        'stream=codec_name,height,width,avg_frame_rate,nb_frames,time_base:frame=best_effort_timestamp','-of','json',str(movie)]
    run=subprocess.run(args,capture_output=True,check=True)
    assert not run.stderr
    doc=json.loads(run.stdout)
    fmt,=doc['streams']
    assert len(doc['frames'])==n==int(fmt['nb_frames'])
    assert (fmt['width'],fmt['height'])==(1920,1080)
    rate=Fraction(fmt['avg_frame_rate'])
    assert rate==30 and all(int(row['best_effort_timestamp'])*Fraction(fmt['time_base'])==i/rate
                            for i,row in enumerate(doc['frames']))
    return dict(file=movie.name,sha256=l.digest(movie),codec=fmt['codec_name'],decoded=n,
                start_pts=0,last_pts=float((n-1)/rate),contiguous_30fps=True)
def analyze():
    assert ROOT==a.DEST.resolve()
    a.verify();a.bind()
    events=a.receipts()
    assert all('RETURN' in events[k] for k in a.FIRST)
    leases={}
    for key,event in events.items():
        if not key.startswith('film'):continue
        assert 'RETURN' in event
        rec=l.read(ROOT/f'lease-{key}.json')
        assert rec['head']==l.head and rec['owner']==event['owner']
        leases[rec['owner']]=rec
    src=ROOT/'v13'
    saved=l.from_file(src,'film')
    desc=l.read(src/'source.json')
    assert desc['head']==l.head and all(l.digest(k)==v for k,v in desc['inputs'].items())
    assert l.digest(src/'film.nb')==l.digest(l.report/desc['studio'])
    assert saved['sha256']==l.digest(src/'film.blend')
    movie=l.read(D/'temporal.json');q=movie['artifacts'][0]['details']
    le=leases[movie['owner']]
    assert le['scene']=='film' and movie['clean'] and movie['head']==l.head
    p.verify_job(D/'export',le)
    req,msg=p.verify_job(D/'neo',le)
    assert movie['source_sha256']==l.digest(src/'film.nb')
    assert q['frames']==q['full_spp_frames']==181 and q['requested_spp']==64
    assert q['gpu'] and q['cpu_frames']==q['single_frame_gpu_frames']==0
    assert req['flags']['NB_CORE_TRACE']==req['flags']['NB_RENDER_CORE']==0
    assert req['flags']['NB_SCENE_TRANSPORT']==l.flag(saved)
    l.require_effective(msg,saved)
    neo=inspect(D/'temporal.mp4',181)
    assert neo['sha256']==movie['movie_sha256']
    neo.update(seconds=q['ms']/1000,owner=movie['owner'],temporal_keys=q['temporal_keys'],
               temporal_interiors=q['temporal_interiors'],reused=q['static_reuse_frames'],cpu_frames=q['cpu_frames'])
    parts=[];pos=0
    for f in sorted(D.glob('cycles-*.json')):
        c=l.read(f);first=c['first'];stop=c['stop']
        assert first==pos<stop<=181 and len(c['times'])==stop-first and min(c['times'])>0
        assert c['spp']==96 and c['clean'] and c['head']==l.head and c['input_sha256']==saved['sha256']
        assert c['device']==['Apple M4 Pro (GPU - 20 cores)']==c['transport']['metal']
        assert c['transport']['seed']==0 and c['blender']==saved['blender']
        request,log=p.verify_job(f.with_suffix(''),leases[c['owner']])
        assert request['command'][-3:-1]==['96',str(first)]
        l.check(c['transport'],saved)
        out=inspect(Path(c['movie']),stop-first)
        assert out['sha256']==c['movie_sha']
        sequence=[int(x.split()[1]) for x in log.splitlines() if x.startswith('FRAME ')]
        assert sequence==list(range(first,stop))
        parts.append(dict(**out,start=first,stop_exclusive=stop,seconds=c['seconds'],owner=c['owner'],receipt=f.name))
        pos=stop
    assert pos==a.film_progress()
    tickets=[dict(scene=key,owner=event['owner'],return_code=event['status'],exclusive=a.exclusive(key))
             for key,event in events.items() if key.startswith('film')]
    clean=all(item['exclusive'] for item in tickets)
    info=dict(head=l.head,neo=neo,cycles=parts,cycles_frames=pos,expected=181,clean_tickets=clean,
              tickets=tickets,full_movies=clean and pos==181,reference_frames=[],linear_light=False,
              certified=False,ratio=None)
    # Record recoverable pictures only, never extend the valid segment or infer its elapsed time.
    bad=D/'cycles-008'
    req=l.read(bad/'request.json')
    log=(bad/'run.log').read_text()
    assert pos==8 and req['head']==l.head and req['owner']==movie['owner']
    assert req['command'][-3:]==['96','8','181']
    assert not bad.with_suffix('.json').exists() and not list(D.glob('refs*.json'))
    assert req['program']==l.digest(req['command'][0]) and req['exclusive_preflight']
    assert 'kIOGPUCommandBufferCallbackErrorInnocentVictim' in log
    assert 'Studio worker changed' in log and 'Metal command buffer error' in log
    assert 'end '+req['owner']+' 2' in log and 'PSO_GENERIC.integrator_queued_shadow_paths_array' in log
    printed=[int(line.split()[1]) for line in log.splitlines() if line.startswith('FRAME ')]
    assert printed==list(range(8,77))
    lost=inspect(D/'cycles96-008-180.mp4',len(printed))
    info['discarded_part']=dict(**lost,first=printed[0],last=printed[-1],error='kIOGPUCommandBufferCallbackErrorInnocentVictim',
                              worker_changed=True,accepted=False,seconds=None,log='cycles-008/run.log')
    assert not info['full_movies'] and not info['certified']
    l.write(info,D/'diagnostic.json')
    print(json.dumps(info,ensure_ascii=False))
if __name__=='__main__':analyze()

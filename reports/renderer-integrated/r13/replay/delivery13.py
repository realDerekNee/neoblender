"""Acquire fresh internal renders, then the fixed holdouts. Never collect a holdout in dry-run mode."""
import os, sys, json, re, csv, shutil, time, math, subprocess as sp
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import lane13 as l
import frozen13 as f
from equal_noise import SUITE

MARK=f.OUT
DEST=MARK/'final'
ZONE=ZoneInfo('Asia/Taipei')
START=int(datetime(2026,12,21,9,0,tzinfo=ZONE).timestamp())
STOP=int(datetime(2026,12,21,11,16,tzinfo=ZONE).timestamp())
FIRST=('junk','spring','monster','classroom','phone_dark','perfume_glass','speaker_light','water','volume','film')
BLIND=('barcelona-pavilion','lone-monk','racing-car','scanlands')
RENDERERS={'phone_dark':256,'perfume_glass':512,'speaker_light':32}
assert set(FIRST)==set(SUITE) and len(FIRST)==10
assert len(set(BLIND))==4 and not set(FIRST).intersection(BLIND)

def checked_now():
    if not START<=time.time()<STOP:raise RuntimeError('outside dedicated measurement window')

def verify():
    f.verify()
    if not __debug__ or not sys.flags.optimize==0:raise RuntimeError('unsafe runtime')
    for line in (MARK/'delivery.sha256').read_text().splitlines():
        sha,path=line.split('  ',1)
        if l.digest(path)!=sha:raise ValueError('delivery code changed: '+path)

def registry():
    return dict(head=f.FROZEN,machine='Mac mini M4 Pro 20 GPU 64 GiB',blender='5.3.0 02f0899d78e3',
        start=START,stop=STOP,suite=list(FIRST),untuned=list(BLIND),blind_spp=32,
        runner=l.digest(MARK/'delivery.sha256'),runtime=l.digest(MARK/'runtime.sha256'),
        renderer=l.digest(MARK/'bench.sha256'))

def setup():
    checked_now()
    verify()
    if DEST.exists():
        assert registry()==l.read(DEST/'registry.json')
        return
    DEST.mkdir()
    names=['saved-controls.json','control/core-r145.json','control/baseline-r12.json','v13/film.nb','v13/source.json']
    for key in ['classroom','monster']:
        names.extend('production/'+key+'/'+item for item in ['common.npy','receipt.json'])
    for item in names:
        src=MARK/item
        dst=DEST/item
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,dst)
        assert l.digest(dst)==l.digest(src)
    (DEST/'queue.log').touch(exist_ok=False)
    l.write(registry(),DEST/'registry.json')

def receipts():
    queue=(DEST/'queue.log').read_text().splitlines()
    jobs={}
    for row in queue:
        stamp,ev,label,*rest=row.split()
        epoch=int(stamp)
        assert START<=epoch<=STOP+15
        rec=jobs.setdefault(label,{})
        assert ev not in rec
        rec[ev]=epoch
        if ev=='TAKE':rec['owner']=rest[0]
        if ev=='END':assert rest[0]==rec['owner']
        if ev=='RETURN':rec['status']=int(rest[0])
    return jobs

def exclusive(label):
    q=receipts().get(label,{})
    complete=all(k in q for k in ('TAKE','END','REQUEST','RETURN','owner'))
    if not complete or q['status']!=0:return False
    assert q['REQUEST']<=q['TAKE']<q['END']<=q['RETURN'] and q['END']-q['TAKE']<570
    lease=l.read(DEST/f'lease-{label}.json')
    return (lease['exclusive'] is True and lease['head']==f.FROZEN and
            lease['scene']==label and lease['owner']==q['owner'])

def film_progress():
    folder=DEST/'film'
    progress=0
    for p in sorted(folder.glob('cycles-*.json')):
        c=l.read(p)
        assert c['first']==progress and c['head']==f.FROZEN and c['clean'] is True
        assert c['stop']-c['first']==len(c['times']) and min(c['times'])>0
        assert c['movie_sha']==l.digest(c['movie'])
        progress=c['stop']
    return progress

def complete_suite():
    if not (DEST/'registry.json').exists() or l.read(DEST/'registry.json')!=registry():return False
    for key in FIRST:
        if not exclusive(key):return False
        if key in RENDERERS:
            base=DEST/'stills'/key
            if not (base/'cycles/record.json').exists() or not list(base.glob('auto*/*record.json')):return False
        if key in ('monster','classroom'):
            base=DEST/'production'/key/'complete'
            if not (base/'cycles_32/record.json').exists() or not list(base.glob('neo_*/record.json')):return False
        if key in ('junk','spring') and not (DEST/'huge'/key/'timed.json').exists():return False
        if key in ('water','volume') and not (DEST/key/'quality.json').exists():return False
        if key=='film':
            if not (DEST/'film/temporal.json').exists() or film_progress()!=181:return False
            if not all(exclusive(k) for k in receipts() if k.startswith('filmseq')):return False
    return True

def blind_source(key):
    # No manifest read or asset path lookup until all ten primary captures are finished.
    if key not in BLIND or not complete_suite():raise RuntimeError('blind set sealed')
    entries=l.read(l.old/'readme-preflight/sources.json')
    def simplify(s):return re.sub('[^a-z]','',s.lower())
    matches=[v for name,v in entries.items() if simplify(key)==simplify(name)
             or simplify(key) in simplify(Path(v['source']).stem)]
    if len(matches)!=1:raise RuntimeError('ambiguous frozen source')
    entry,=matches
    library=(l.report.parent/'.scene-library/dl').resolve()
    src=(library/entry['source']).resolve()
    assert src.is_relative_to(library) and src.stat().st_size==entry['size']
    assert l.digest(src)==entry['sha256']
    return src,entry

def bind():
    assert l.read(DEST/'registry.json')==registry()
    l.o=DEST
    # Read-only, high-sample references only. No timings or previous render outputs.
    old=l.reference
    def shared(name):
        l.o=MARK
        try:return old(name)
        finally:l.o=DEST
    l.reference=shared

def product(key):
    l.name=key
    l.saved=l.from_file(l.o,key)
    l.ref_path=l.reference(key)
    l.ref=l.load(l.ref_path/'common.npy')
    l.disp=l.load(l.ref_path/'common.png')
    l.base=l.o/'stills'/key
    l.cycap=RENDERERS[key]
    ctrl=l.cycles()
    opts=l.read(DEST/'control/core-r145.json')['selected'][0]['environment']
    for k in ['NB_CORE_NET','NB_CORE_AUX','NB_CORE_LOW_AUX','NB_CORE_OIDN_BATCH','NB_PHYSICS_REFERENCE','NB_GLASS_RESOLVE']:
        opts.pop(k,None)
    plan=l.read(MARK/'recipes.json')[key]
    for cap,s in plan:
        complete=True
        for seed in (365,2027,7919):
            l.require_budget(12+.085*cap)
            item=l.neo('auto'+str(s),cap,seed,dict(opts,NB_ADAPTIVE=s))
            if not l.passes(item['linear'],ctrl['linear']):
                complete=False
                break
        # A numerical pass alone never ends the perfume inspection.
        if key!='perfume_glass' and complete:break

def run(label):
    checked_now()
    if not l.owner or l.api.LOCK.read_text().strip()!=l.owner:raise RuntimeError('no FIFO lease')
    verify()
    bind()
    sequence=bool(re.fullmatch(r'filmseq[1-9][0-9]*',label))
    if label not in FIRST+BLIND and not sequence:raise ValueError(label)
    if label in BLIND and not complete_suite():raise RuntimeError('blind set sealed')
    if sequence and not (exclusive('film') and 8<=film_progress()<181):raise RuntimeError('no unfinished movie')
    if label=='junk' and shutil.disk_usage(DEST).free<5.75*2**30:raise RuntimeError('insufficient export space')
    l.budget=553 if sequence else {'water':420,'volume':445,'film':553,'spring':425,'junk':425,
        'monster':330,'classroom':330,'perfume_glass':350}.get(label,530 if label in BLIND else 305)
    l.eligible=l.eligibility()
    l.write(dict(owner=l.owner,head=l.head,scene=label,exclusive=l.eligible,limit=l.budget),DEST/f'lease-{label}.json')
    if not l.eligible:raise SystemExit(75)
    if label in RENDERERS:product(label)
    elif label in ('classroom','monster'):
        from delivery_real13 import run as real
        real(l,label)
    elif label in ('junk','spring')+BLIND:
        from delivery_large13 import run as large
        large(l,label)
    elif label in ('volume','water'):
        import media13
        getattr(media13,label)(l)
    elif label=='film' or sequence:
        from delivery_film13 import run as film
        film(l,sequence)
    else:raise ValueError(label)

if __name__=='__main__':
    if sys.argv[1:] == ['check']:verify(); print(registry())
    elif sys.argv[1:]==['start']:setup()
    else:run(sys.argv[1])

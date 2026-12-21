"""Recompute the external diagnostic exports only. Never imports their times as suite observations."""
from pathlib import Path
import sys,json,hashlib,csv,numpy as np,statistics
sys.path.insert(0,str(Path.cwd()/'.integrate/rc14'))
import metrics13 as m
root=Path('../../neoblender-renderer').resolve()
out=root/'integrated/r14/candidates/bistro'
ext=root/'first-frame/r11/metal'
base=(out/'base.txt').read_text().strip()
patch=(out/'input.sha256').read_text().split()[0]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(p):
    return json.loads(p.read_text())
def resolve(name):
    p=Path(name)
    p=(p if p.is_absolute() else ext/p).resolve()
    assert (p.is_relative_to(root/'integrated') or p.is_relative_to(ext)) and not any(k in str(p).lower() for k in ('lone-monk','barcelona','scanlands','racing-car'))
    return p
assert (ext/'base.txt').read_text().strip()==base
def verify(sc):
    d=ext/sc
    timed=get(d/'timed.json');s=get(d/'scores.json')
    assert timed['patch']==patch and timed['base']==base and timed['scene']==s['scene']==sc
    assert timed['owner']==s['owner'] and timed['shape']==s['shape']
    ref=s['ref']
    paths=[resolve(name) for name in ref['paths']]
    assert [digest(p) for p in paths]==ref['hashes']
    def read(p):
        if p.suffix=='.npy':return m.load(p)
        if p.suffix in ('.rgb','.f32'):return np.fromfile(p,dtype='<f4').reshape(s['shape']).astype(float)
        raise ValueError('unrecognized raw reference')
    refmap=np.mean([read(p) for p in paths],axis=0)
    assert list(refmap.shape)==s['shape']
    sides={'A':[],'B':[]}
    for row in timed['rows']:
        which=row['side']
        p=resolve(row['raw'])
        assert p.is_relative_to(d/which) and row['digest']==digest(p)
        assert row['display']==digest(resolve(row['img']))
        assert np.isclose(row['warm'],statistics.median(row['times'])) and min(row['times'])>0
        score=m.score(read(p),refmap)
        idx=row.get('index',1)
        pair,=[t for t in s['pairs'] if t['seed']==row['seed'] and t['index']==idx]
        assert all(abs(score[k]-pair[which][k])<1e-6 for k in ('noise_pct','bias_pct','worst_pct','nrmse_pct'))
        sides[which].append(dict(seed=row['seed'],index=idx,ms=row['warm'],score=score,sha=row['digest']))
    assert len(sides['A'])==len(sides['B'])==len(s['pairs'])
    ms={side:statistics.median(r['ms'] for r in rows) for side,rows in sides.items()}
    return dict(head=base,patch=patch,external_only=True,ref_sha=ref['hashes'],owner=s['owner'],times=ms,
                delta_pct=100*(ms['B']/ms['A']-1),sides=sides)
check={}
for key in ('phone_dark','perfume_glass','speaker_light','monster','classroom','spring','junk','volume','water','film'):
    if not (ext/key/'scores.json').exists():continue
    try:
        data=verify(key)
        check[key]=data
        print(key,'heat %',round(data['delta_pct'],3),'worst noise A B',
              *(round(max(q['score']['noise_pct'] for q in v),6) for v in data['sides'].values()))
    except Exception as e:
        import traceback
        check[key]=dict(error=traceback.format_exc())
        print(key,str(e)[:100],check[key]['error'].splitlines()[-2][:80])
(out/'external-recomputed.json').write_text(json.dumps(check,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

"""Audit R17's actual display crops. Diagnose matched noisy films separately."""
import csv, hashlib, sys
from pathlib import Path
import numpy as np
from PIL import Image
from review_aov import read_film, read_aov, detail, rms

R = Path(__file__).resolve().parent
D = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else R
I = R
old = D.parent / '.lag'
seeds = (73, 389, 607)
full_seeds = (365, 2027, 7919)
rows = []


def png(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=float)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gradient(rgb):
    return np.concatenate([np.diff(rgb, axis=i).flatten() for i in (0, 1)])


def describe(scale, part, trial, x, ref, other=None):
    error = x - ref
    signal = gradient(ref)
    transfer = [np.dot(gradient(v), signal) / np.dot(signal, signal) for v in x]
    row = dict(scale=scale, part=part, trial=trial, samples=len(x),
               mae=abs(error).mean(), mean_delta=error.mean(), edge_response=np.mean(transfer),
               rmse=rms(error))
    if len(x) > 1:
        row.update(detail(x, ref))
    if 'display' in scale:
        row['off24'] = np.mean([np.sum(abs(e).max(-1) > 24) for e in error])
    if other is not None:
        row['guide_switch_rms'] = rms(x - other)
    rows.append(row)


with (I/'r17-reflection-parts.csv').open() as f:
    source = list(csv.DictReader(f))
boxes = {r['part']: tuple(int(r[k]) for k in ('x','y','u','v')) for r in source}
assert len(boxes) == 4
boxes.update(corner=(710,525,745,570), band=(710,570,745,720), all=(495,525,785,720))
panel = png(I/'r17-reflection.png')
tiles = []
for x, y in [(8,33), (598,33), (8,460), (598,460), (8,887)]:
    tile = panel[y:y+390, x:x+580]
    rgb = tile[::2, ::2]
    assert np.array_equal(tile, rgb.repeat(2,0).repeat(2,1))
    tiles.append(rgb)
with (I/'r17-regions.csv').open() as f:
    recorded = {r['name']: r['input_sha'] for r in csv.DictReader(f)}
assert np.array_equal(png(old/'perfume_glass.png')[525:720,495:785], tiles[0])
for seed,tile in zip(full_seeds, tiles[2:]):
    p, = (old/'high/p'/f'base-{seed}').glob('*.png')
    assert digest(p) == recorded[f'Neo {seed}']
    assert np.array_equal(png(p)[525:720,495:785], tile)

for r in source:
    a,b,c,d=boxes[r['part']]
    x = tiles[1 if r['trial']=='cycles' else 2+full_seeds.index(int(r['trial'].split('-')[-1]))]
    e = abs(x-tiles[0])[b-525:d-525,a-495:c-495]
    assert np.isclose(e.mean(), float(r['mae'])) and (e.max(-1)>24).sum()==int(r['off24'])

gt = np.load(D/'perfume_glass-small.npy').astype(float)
paths = {k:[D/'pairedguide/p'/f'{k}-{s}' for s in seeds] for k in ['full','integrated']}
aov = {k:np.stack([read_aov(p) for p in pp]) for k,pp in paths.items()}
assert np.array_equal(aov['full'][:,0], aov['integrated'][:,0])
linear = {k:np.stack([read_film(p) for p in pp]) for k,pp in paths.items()}
linear['raw'] = aov['full'][:,0]
def arm(k,seed,batch="firm"):
    f = sorted((D/batch/'p').glob(f'{k}??-{seed}'))
    assert len(f)==2 and digest(next(f[0].glob('*.f32')))==digest(next(f[1].glob('*.f32')))
    return f[0]
display = {}
for k in 'ACBD':
    runs=[arm(k,s) for s in seeds]
    linear[k]=np.stack([read_film(p) for p in runs])
    display[k]=np.stack([png(next(p.glob('*.png'))) for p in runs])
linear['cycles']=read_film(D/'firm/p/cy')[None]
display['cycles']=png(next((D/'firm/p/cy').glob('*.png')))[None]
if (D/'corner/p/cy').is_dir():
    for k in 'ABC':
        runs = [arm(k, s, 'corner') for s in seeds]
        key = 'corner-'+k
        linear[key] = np.stack([read_film(p) for p in runs])
        display[key] = np.stack([png(next(p.glob('*.png'))) for p in runs])
    linear['corner-cycles'] = read_film(D/'corner/p/cy')[None]
    display['corner-cycles'] = png(next((D/'corner/p/cy').glob('*.png')))[None]
display_ref=png(D/'mixed/p/display/ref8192.png')
for part,(a,b,c,d) in boxes.items():
    block=np.stack(tiles)[:,b-525:d-525,a-495:c-495]
    describe('R17-display',part,'cycles',block[1:2],block[0])
    describe('R17-display',part,'bounded',block[2:],block[0])
    for seed,frame in zip(full_seeds,block[2:]):
        describe('R17-display',part,str(seed),frame[None],block[0])
    # Same projected rectangle. Round both shared edges down to avoid overlap.
    sl = np.s_[:,b//2:d//2,a//2:c//2]
    for k,x in linear.items():
        other = {'full':'integrated','integrated':'full'}.get(k)
        describe('640-linear',part,k,x[sl],gt[None][sl][0],linear[other][sl] if other else None)
    for k,x in display.items():
        describe('640-display',part,k,x[sl],display_ref[None][sl][0])
with (R/'reflection.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
print('Verified R17 panel, three PNG fingerprints, all 16 partitions and all three raw matches')
for r in rows:
    if r['part'] in ('corner','band','center','all') and r['trial'] not in ('365','2027','7919','A','C'):
        print(r['part'],r['scale'],r['trial'],*(round(r.get(k,0),5) for k in ('mae','rmse','random_share','edge_response','guide_switch_rms')))

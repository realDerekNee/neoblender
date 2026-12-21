"""Read-only pixel QA for a failed ticket. Never supply evidence or approval for the scoring API."""
from pathlib import Path
import subprocess as sp, json, hashlib, csv
import numpy as np
from PIL import Image
d=Path(__file__).resolve().parent
def sha(p):
    with Path(p).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
folder=d/'discarded-perfume'
src=d/'stills/perfume_glass'
assert ' RETURN perfume_glass 76' in (d/'queue.log').read_text()
assert not (d/'review').exists()
assert 'Caused GPU Hang Error' in (src/'auto0.001-512-7919/run.log').read_text()
folder.mkdir(exist_ok=True)
ctrl=read(src/'cycles/record.json')
reference=d.parents[1]/'r11/references/perfume_glass/common.png'
def pixels(p):return np.array(Image.open(p).convert('RGB'),dtype='int16')
truth=pixels(reference)
def metrics(p):
    err=np.abs(pixels(p)-truth)
    return {key:float(err[y1:y2,x1:x2].mean()) for key,(x1,y1,x2,y2) in dict(
        dark=(619,393,678,462),right=(710,304,775,475),reflection=(495,525,785,720)).items()}
cy=ctrl['row']['png']
assert sha(cy)==ctrl['display']
data={'eligible':False,'reason':'ticket returned 76, Metal hang','head':ctrl['head'],'owner':ctrl['owner'],'ref':sha(reference),'cy_display':sha(cy),'cycles_mae':metrics(cy),'pairs':[]}
for p in sorted(src.glob('auto*/record.json')):
    t=read(p)
    assert all(ctrl[k]==t[k] for k in ('head','owner','reference'))
    b=t['row']['png']
    assert sha(b)==t['display']
    pic=folder/(p.parent.name+'.png')
    if not pic.exists():
        op=';'.join(f'[{i}:v]format=rgb24,crop=300:496:490:224,scale=600:992:flags=neighbor,format=rgb24[p{i}]' for i in range(2))+';[p0][p1]hstack=inputs=2'
        sp.run(['ffmpeg','-v','error','-n','-filter_complex_threads','1','-hwaccel','none','-i',cy,'-hwaccel','none','-i',b,'-filter_complex',op,'-frames:v','1','-threads','1',pic],check=True,timeout=14)
    crop=np.hstack([pixels(k)[224:720,490:790] for k in [cy,b]])
    assert np.array_equal(pixels(pic),crop.repeat(2,0).repeat(2,1))
    data['pairs'].append(dict(image=pic.name,sha256=sha(pic),display=t['display'],mae=metrics(b)))
(folder/'screen.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
print('Excluded',data['owner'],len(data['pairs']),'crops only')

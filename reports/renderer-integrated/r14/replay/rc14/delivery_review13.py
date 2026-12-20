"""Inspect the exact timed frames. Never translate a global noise pass to visual approval."""
from pathlib import Path
import subprocess as sp, json
from PIL import Image
import numpy as np
import lane13 as l
from delivery13 import DEST,verify,bind,exclusive
import equal_noise as e

KEY='perfume_glass'
folder=DEST/'review'

def inspect():
    verify()
    bind()
    if not exclusive(KEY):raise ValueError('perfume ticket incomplete')
    folder.mkdir(exist_ok=True)
    stills=DEST/'stills'/KEY
    ctrl=l.read(stills/'cycles/record.json')
    results=[]
    def picture(rec):
        p=Path(rec['row']['png'])
        assert l.digest(p)==rec['display']
        return p
    reference=l.reference(KEY)/'common.png'
    def read(p):return np.array(Image.open(p).convert('RGB'),dtype='int16')
    truth=read(reference)
    cy=picture(ctrl)
    def score(p):
        diff=np.abs(read(p)-truth)
        return {key:float(diff[y:v,x:u].mean()) for key,(x,y,u,v) in dict(
              dark=(619,393,678,462),right=(710,304,775,475),reflection=(495,525,785,720)).items()}
    for record in sorted(stills.glob('auto*/record.json')):
        r=l.read(record)
        assert ctrl['reference']==r['reference'] and ctrl['head']==r['head']==l.head and ctrl['owner']==r['owner']
        name=record.parent.name
        paths=[cy,picture(r)]
        pic=folder/f'{name}.png'
        if not pic.is_file():
            op=';'.join(f'[{i}:v]format=rgb24,crop=300:496:490:224,scale=600:992:flags=neighbor,format=rgb24[p{i}]' for i in range(2))+';[p0][p1]hstack=inputs=2'
            sp.run(['ffmpeg','-v','error','-n','-filter_complex_threads','1','-hwaccel','none','-i',paths[0],
                '-hwaccel','none','-i',paths[1],'-filter_complex',op,'-frames:v','1','-threads','1',pic],check=True,timeout=18)
        expected=np.hstack([read(p)[224:720,490:790] for p in paths])
        assert np.array_equal(read(pic),expected.repeat(2,0).repeat(2,1))
        results.append(dict(name=name,raw=r['raw'],neo=r['display'],cycles=ctrl['display'],sha=l.digest(pic),
           numeric=e.passes(r['linear'],ctrl['linear']),mae=score(paths[1])))
    l.write(dict(head=l.head,owner=ctrl['owner'],scale=2,cy_mae=score(cy),results=results),folder/'evidence.json')
    # Decisions are never generated as passing. Must be filled only after comparing actual pixels.
    if not (folder/'decisions.json').exists():
        l.write({r['name']:dict(sha=r['sha'],dark=None,right=None,reflection=None,comment='') for r in results},folder/'decisions.json')
    for r in results:print(r['name'],r['numeric'],r['mae'])

def approved(rows):
    ctrl,=[r for r in rows if r['tag']=='cycles']
    if not ((folder/'evidence.json').exists() and (folder/'decisions.json').exists()):return [ctrl]
    proof=l.read(folder/'evidence.json')
    assert proof['head']==ctrl['head']==l.head and proof['owner']==ctrl['owner'] and proof['scale']==2
    decisions=l.read(folder/'decisions.json')
    selected=[ctrl]
    for r in rows:
        if r['tag']=='cycles':continue
        key=f"{r['tag']}-{r['cap']}-{r['seed']}"
        item,=[k for k in proof['results'] if k['name']==key]
        assert item['neo']==r['display'] and item['cycles']==ctrl['display'] and r['raw']==item['raw']
        q=decisions.get(key,{})
        if not all(q.get(field) is True for field in ('dark','right','reflection')):continue
        assert q.get('comment','').strip() and q['sha']==item['sha']==l.digest(folder/(key+'.png'))
        selected.append(r)
    return selected

if __name__=='__main__':inspect()

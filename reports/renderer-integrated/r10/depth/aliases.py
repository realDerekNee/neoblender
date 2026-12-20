"""Reconstruct erroneous MatG.flags built by the old upload, without altering inputs."""
import json,csv,hashlib
from pathlib import Path
from collections import Counter
d=Path(__file__).resolve().parent
rows=[]
scenes={}
aliases={'tinted_gloss':(25,'diffuse','MatG.flags[29]'),'alpha_gloss':(26,'glossy','TexMatG.ids1.w[3]'),'noise_bump':(24,'camera','MatG.flags[30]')}
for case in ['classroom/int10b','monster/int10a','classroom/int10','monster/int10']:
    file=Path('target/production')/case/'scene.json'
    if not file.is_file(): continue
    obj=json.loads(file.read_text())
    blocks=Counter()
    for name,n,*_ in obj['blocks']:blocks[name]+=n
    assert sum(blocks.values())==obj['triangles']
    hit=set()
    for name,m in obj['materials'].items():
        for k,(bit,ray,new) in aliases.items():
            if not m.get(k):continue
            if k=='tinted_gloss':assert 'fixed_gloss' in m
            hit.add(name)
            rows.append(dict(capture=case,material=name,triangles=blocks[name],feature=k,old_bit=bit,unexpected_hide=ray,new_field=new))
    scenes[case]=dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),materials=len(hit),triangles=sum(blocks[m] for m in hit),total=obj['triangles'])
    print(case,len(hit),scenes[case]['triangles'])
with (d/'aliases.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
(d/'aliases.json').write_text(json.dumps(scenes,indent=2)+'\n')

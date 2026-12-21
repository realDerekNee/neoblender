"""Read only the new capture directory. Write all 14 rows, including failures, and the README subset."""
import json,csv,statistics,traceback
from pathlib import Path
from datetime import datetime
import delivery13 as a, lane13 as l, equal_noise as e, proof13 as p, extra_proof13 as extra
from delivery_review13 import approved

d=a.DEST
PAIRS=('monster','classroom','spring','junk','perfume_glass','phone_dark')+a.BLIND
NAME={'junk':('junkshop','杂货店','Junk Shop'),'spring':('spring','春天','Spring'),
  'monster':('monster','怪兽','Monster'),'classroom':('classroom','教室','Classroom'),
  'perfume_glass':('perfume','香水','Perfume'),'phone_dark':('phone','手机','Phone'),
  'speaker_light':('speaker','音箱','Speaker'),'water':('water','焦散','Caustics'),
  'volume':('volume','体积光','Volume'),'film':('film','六秒手机片','Phone film'),
  'barcelona-pavilion':('barcelona-pavilion','巴塞罗那馆','Barcelona Pavilion'),
  'lone-monk':('lone-monk','独行僧','Lone Monk'),'racing-car':('racing-car','赛车','Racing car'),
  'scanlands':('scanlands','扫描地貌','Scanlands')}
assert set(NAME)==set(a.FIRST+a.BLIND)
DESC={
'monster':('毛发与场景照明','Fur and scene lighting'),
'classroom':('室内间接光','Indirect indoor light'),
'spring':('Blender Studio 制作场景','Blender Studio production scene'),
'junk':('Blender Studio 制作场景','Blender Studio production scene'),
'perfume_glass':('玻璃、暗部与倒影','Glass, shadows and reflections'),
'phone_dark':('产品布光与高光','Product lighting and highlights'),
'barcelona-pavilion':('建筑、阳光与玻璃','Architecture, daylight and glass'),
'lone-monk':('室内外与曝光','Interior and exterior exposure'),
'racing-car':('车漆与反射','Automotive paint and reflections'),
'scanlands':('风景与地貌','Landscape and terrain')}
def physical():
    assert l.read(a.MARK/'post-r10/receipt.json')['head']==(a.MARK/'base.txt').read_text().strip()
    if not (a.MARK/'post-r10/metal.ok').exists():return False
    for backend in ('cpu','metal'):
        for mode in ('product','physics'):
            for tag,n in [('common',45),('needle',6)]:
                path=a.MARK/f'post-r10/{backend}-{mode}-{tag}.csv'
                if not path.is_file():return False
                with path.open() as f:rows=list(csv.DictReader(f))
                if len(rows)!=n or len(set(r['check'] for r in rows))!=n or not all(r['passed']=='True' for r in rows):return False
    return True

def verdict(key):
    lease=l.read(d/('lease-'+key+'.json'))
    if key in a.RENDERERS:
        proof=p.still(key,key,lease)
        if key=='perfume_glass':
            if (d/(key+'-trials.csv')).is_file():
                (d/'perfume-complete.csv').write_bytes((d/(key+'-trials.csv')).read_bytes())
            return p.still(key,key,lease,visual=approved)
        return proof
    if key in ('water','volume'):rows,seeds=extra.media(key,lease,p.verify_job)
    elif key in ('spring','junk','monster','classroom')+a.BLIND:
        rows,seeds=extra.large(key,lease,p.verify_job,untuned=key in a.BLIND)
    else:return None
    return p.one(key,key,rows,seeds) if rows else None

def render():
    a.verify()
    a.bind()
    p.out=d
    reg=a.registry()
    phases=a.receipts()
    safety=physical()
    checks={};errors={};rows=[]
    source='reports/renderer-integrated/r14/final2/final/summary.csv'
    for i,key in enumerate(a.FIRST+a.BLIND):
        ident,cn,en=NAME[key]
        owner=phases.get(key,{}).get('owner')
        row=dict(scene=key,id=ident,name_zh=cn,name_en=en,head=l.head,owner=owner,untuned=key in a.BLIND,
                machine=reg['machine'],blender=reg['blender'],physical=safety,certified=False,detail_200pct=None,
                temporal=False if key=='film' else None,cycles_ms=None,neo_ms=None,ratio=None,
                result='封存' if key in a.BLIND else '缺测',source=source+':'+str(i+2))
        rows.append(row)
        if key not in phases:continue
        row['result']='未完整结束或未独占'
        try:
            if not a.exclusive(key):continue
            if key=='film':
                progress=a.film_progress()
                row['result']=f'Cycles {progress}/181 帧，缺整段线性与时间复验'
                continue
            result=verdict(key)
            row['result']='无合格全种子配对'
            if key=='perfume_glass':
                row['result']='缺 200% 三处复核或数值未过'
                row['detail_200pct']=bool(result)
            if not result:continue
            assert result['head']==l.head and result['owner']==owner
            checks[key]=result
            row.update(cycles_ms=result['cycles_ms'],neo_ms=result['neo_ms'])
            if safety:
                row.update(certified=True,ratio=row['cycles_ms']/row['neo_ms'],result='通过')
            else:row['result']='缺物理验收'
        except Exception:
            row['result']='证据核验未过'
            errors[key]=traceback.format_exc()
    board={r['scene']:r for r in rows}
    internal=e.summarize([board[k] for k in e.SUITE])
    blind_win=all(board[k]['certified'] and board[k]['ratio']>1 for k in a.BLIND)
    hero=[]
    for k in PAIRS:
        r=board[k]
        hero.append({**{key:r[key] for key in ('id','untuned','result','source')},'build':l.head,
              'en':r['name_en'],'zh':r['name_zh'],'detail_en':DESC[k][1],'detail_zh':DESC[k][0],
              'cycles_s':r['cycles_ms']/1000 if r['cycles_ms'] else None,'neo_s':r['neo_ms']/1000 if r['neo_ms'] else None,'x':r['ratio']})
    assert len(hero)==10 and len(set(r['id'] for r in hero))==10 and sum(x['untuned'] for x in hero)==4
    data=dict(status='final' if all(x['x'] for x in hero) else 'incomplete',
        final_build=dict(commit=l.head,machine=reg['machine'],blender=reg['blender'],
           threshold='共用高样本 Cycles 参考，计时各种子线性噪声不高于 Cycles，整图偏差 ≤2%、每通道 ≤3%，物理、适用的时序及香水 200% 复核通过。'),
        scenes=hero,holdout_win=blind_win)
    data['final_build']['branch']='explore/renderer-integrated'
    data['updated']=datetime.now(a.ZONE).date().isoformat()
    data['suite']=dict(build=l.head,machine=dict(en=reg['machine'],zh=reg['machine']),
        engines=dict(en='NeoBlender Metal vs Blender Cycles Metal, '+reg['blender'],
                     zh='NeoBlender Metal 对 Blender Cycles Metal，'+reg['blender']),
        quality=dict(zh=data['final_build']['threshold'],
            en='Every measured seed must match Cycles linear noise against a common reference, with 2% full-image and 3% channel bias limits. Physical, temporal and 200% glass inspection checks also apply.'),
        resolution='720p / 1080p',source=source,scenes=data.pop('scenes'))
    data.update(highlights=dict(items=[]),video=dict(items=[]),first_frame=None,compare=None)
    p.dump('summary.csv',rows)
    for name,val in [('results',data),('verified',checks),('errors',errors),('internal',internal)]:l.write(val,d/(name+'.json'))
    print(json.dumps([(x['id'],x['result'],x['ratio']) for x in rows],ensure_ascii=False))
    if errors:raise RuntimeError('inspect errors.json')
if __name__=='__main__':render()

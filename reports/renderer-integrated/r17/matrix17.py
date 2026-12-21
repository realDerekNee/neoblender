"""Build the main development matrix. Never borrow a cell from a later R1 binary."""
from verify17 import rows,root,recheck,need,summary
from pathlib import Path
import math,csv,json,collections
def coverage():
    items,leases,trees=recheck()
    regular='phone_dark perfume_glass speaker_light classroom monster volume water film spring junk'.split()
    extra='lone-monk barcelona-pavilion racing-car scanlands'.split()
    matrix={}
    for name,tree in trees.items():
        for s in regular+extra:
            matrix[name,s]=dict(stage=name,tree=tree,scene=s,scope='internal' if s in regular else 'development',
                engine='',lease='',neo_ms=None,cycles_ms=None,delta_ms=None,matched_ratio=None,diagnostic_ratio=None,state='no_accepted_pair')
    for z in summary(items,leases,trees):
        x=matrix[z['tag'],z['scene']]
        if x['engine']:
            # A common boundary tree was run twice to compare consecutive stages within their own leases.
            need(x['stage']=='interior' and x['scene']=='monster' and x['engine']==z['engine']=='production'
                 and {x['lease'],z['owner']}=={'45659','46557'},'unexpected duplicate')
            x.update(lease=x['lease']+'+'+z['owner'],neo_ms=None,cycles_ms=None,delta_ms=None,
                     matched_ratio=None,diagnostic_ratio=None,state='two_independent_anchors_see_recomputed')
            continue
        diagnostic=z['engine']=='production'
        matched=z['ratio'] is not None
        x.update(lease=z['owner'],engine=z['engine'],neo_ms=z['ms'],cycles_ms=z['cy_ms'],
                 delta_ms=z['ms']-z['cy_ms'],matched_ratio=None if diagnostic else z['ratio'],
                 diagnostic_ratio=z['ratio'] if diagnostic else None,
                 state='quality_failed' if not matched else 'matched_diagnostic' if diagnostic else 'matched')
    for z in rows('elements.csv'):
        x=matrix[z['stage'],z['scene']]
        need(z['scene']=='volume' and not x['engine'] and x['tree']==z['tree'] and leases[z['owner']]==z['label'],'volume owner')
        ms,cy,noise,ref,b,w,cb,cw=[float(z[k]) for k in ('ms','c_ms','noise','c_noise','bias','worst','c_bias','c_worst')]
        need(all(math.isfinite(y) for y in (ms,cy,noise,ref,b,w,cb,cw)) and min(ms,cy)>0 and min(noise,ref,w,cw)>=0,'volume data')
        passed=noise<=ref and max(abs(b),abs(cb))<=2 and max(w,cw)<=3
        need(str(passed)==z['numeric'],'volume score')
        x.update(lease=z['owner'],engine='volume-wavefront',neo_ms=ms,cycles_ms=cy,delta_ms=ms-cy,
                 state='quality_failed' if not passed else 'numeric_only')
    film=root/'film-evidence.json'
    if film.is_file():
        a=json.loads(film.read_text())
        need(a['tree']==trees['aux'] and leases[a['owner']]=='movie0' and a['ratio'] is None,'film owner')
        need(a['neo']['frames']==181 and not a['linear'],'movie format')
        x=matrix['aux','film']
        m=a['neo']['ms']
        x.update(lease=a['owner'],engine='serial-temporal',neo_ms=m,state='incomplete_control')
        if a['cycles_frames']==181:
            stop=0
            for i,z in enumerate(a['segments']):
                need(z['first']==stop and z['spp']==96 and z['head']==a['tree'] and z['clean'] and z['seconds']>0,'segment')
                need(leases[z['owner']]=='movie'+str(i),'segment owner')
                stop=z['stop']
            need(stop==181 and sum(z['seconds'] for z in a['segments'])==a['cycles_s'],'sequence')
            x.update(lease='+'.join(z['owner'] for z in a['segments']),cycles_ms=a['cycles_s']*1000,
                     delta_ms=m-a['cycles_s']*1000,state='display_only')
    need(len(matrix)==len(trees)*14==280,'incomplete census')
    return list(matrix.values())
if __name__=='__main__':
    data=coverage()
    with (root/'matrix.csv').open('w') as f:
        c=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        c.writeheader()
        c.writerows(data)
    for subset in (data,[x for x in data if x['stage']=='aux']):
        print(len(subset),dict(collections.Counter(z['state'] for z in subset)))

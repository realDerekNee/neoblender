"""Feed rectangles and their true orientation to the independent FP64 tracer."""
import hashlib,json,math,subprocess,sys
from pathlib import Path
from controls import make

def sub(a,b):
    return [x-y for x,y in zip(a,b)]

def text(s):
    c=s['camera']
    header=[s['w'],s['h'],*c['position'],*c['target'],*c['up'],36/c['lens_mm'],s['world']['bg_color'][0]]
    if s['lights']:
        l,=s['lights']
        header+=[*l['kind']['position'],l['kind']['size'][0],l['energy']]
    else:
        header+=[0]*5
    lines=[]
    for o in s['objects'].values():
        m=o['material']
        is_light=m.get('emission_strength',0)
        color=[x*is_light for x in m['emission']] if is_light else m['base_color']
        for a,b in zip(o['faces'][::2],o['faces'][1::2]):
            assert a[0]==b[0] and a[2]==b[1]
            x,y,t,z=[o['vertices'][i] for i in [*a,b[2]]]
            r,d=sub(y,x),sub(z,x)
            assert math.dist(sub(t,y),d)<1e-8 and abs(sum(i*j for i,j in zip(r,d)))<1e-7
            lines.append([2 if is_light else int(m['transmission']),*color,m['ior'],m['roughness']**2,*x,*r,*d])
    return ''.join(' '.join(map(str,line))+'\n' for line in [header+[len(lines)],*lines])

def run(binary,source,folder,group,threads):
    jobs=make(source,'physics')
    folder.mkdir(exist_ok=True,parents=True)
    # Defined from the projected footprint of the bottom of the prism.
    for label in ('witness','f04','original'):
        if group!=label:continue
        for variant in ('touch','air','overlap','floorfirst'):
            if label=='original' and variant not in ('touch','floorfirst'):continue
            name=label+'_'+variant
            if label=='original':
                s=json.loads(Path(source).read_text())['frames']['f04']
                roi=[168,274,144,40]
            else:
                s=jobs[label+'_'+('touch' if variant=='floorfirst' else variant)+'_0']
                roi=[34,19,28,10] if label=='witness' else [62,96,56,24]
            data=text(s).encode()
            (folder/(name+'.txt')).write_bytes(data)
            spp={'original':512,'f04':1024,'witness':1024}[label]
            for i,seed in enumerate((417391,819157)):
                dest=folder/f'{name}_{i}.f64'
                subprocess.run([binary,*map(str,roi),str(spp),str(seed),str(int(variant=='floorfirst')),threads,dest],input=data,check=True)
                assert dest.stat().st_size==roi[2]*roi[3]*24
                print(name,i,seed,roi,spp,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],Path(sys.argv[3]),sys.argv[4],sys.argv[5])

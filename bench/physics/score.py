"""Auditable linear-light checks. All relative numbers are in percent."""
import csv, json, math
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import brentq
from functools import lru_cache
from build import refs,work
from fixtures import build
base=build()['cases']
pi=math.pi

def load(p,h,w):
    return np.fromfile(p,'<f4').astype(float).reshape(h,w,3)

def pixels(c):
    h,w=c['h'],c['w']
    y,x=np.mgrid[:h,:w]
    dx=c['camera']['position'][2]*36/c['camera']['lens_mm']/w
    return (x+.5-w/2)*dx,(h/2-y-.5)*dx

def rect(x,y,a,b,c,d,z):
    # Integral of z²/(x²+y²+z²)² / pi over aligned parallel rectangles.
    def F(x,y):
        X,Y=np.hypot(z,x),np.hypot(z,y)
        return (x/X*np.arctan(y/X)+y/Y*np.arctan(x/Y))/(2*pi)
    return F(b-x,d-y)-F(a-x,d-y)-F(b-x,c-y)+F(a-x,c-y)

def point_sum(c):
    x,y=pixels(c)
    rho=c['objects']['p']['material']['base_color'][0]
    v=0.
    for l in c['lights']:
        a,b,z=l['kind']['position']
        v+=rho*z*l['energy']*np.array(l['color'])/(4*pi*pi*((x-a)**2+(y-b)**2+z*z)[:,:,None]**1.5)
    return v

@lru_cache(None)
def truth(k):
    c=base.get(k,base['clearChannel'] if k in ('box','absorber','flight') else base['bounce'])
    x,y=pixels(c)
    if k in ('box','absorber','flight'):
        sig=np.array([0,.5,1] if k=='box' else [.15,.6,1.4])
        return np.exp(-sig*np.sqrt(1+(x*x+y*y)/4)[:,:,None])
    if k=='tinyvirtual':
        x=x+1
        return 400*.8*rect(x,y,-1.02,-np.clip(1.1*x/.9,.98,1.02),-.02,.02,2)
    if k=='area': return .8*rect(x,y,-1,1,-1,1,2)
    if k=='virtual':
        x=x+1
        # Sightline to the virtual light must hit the mirror below z=.9.
        return .8*rect(x,y,-1.4,-np.clip(1.1*x/.9,.6,1.4),-.4,.4,2)
    if k=='beer': return np.exp(math.log(.02)/5*(1-np.exp(-2))*np.sqrt(1+(x*x+y*y)/4))
    if k.startswith('di') and k[2:].isdigit():
        return point_sum(c)
    if k=='scatter':
        # Along each ray integrate sigma_s exp(-sigma_t*(t+r)) I/(4 pi r²).
        T=np.sqrt(x*x+y*y+4)
        t,w=np.polynomial.legendre.leggauss(80)
        s=np.array([.2,.5,1.])
        total=0.
        for a,b in zip((1+t)/2,w/2):
            r=np.sqrt((.7-a*x)**2+(a*y)**2+(2*a-1)**2)
            total+=b*(T/r**2)[:,:,None]*s*np.exp(-s*(a*T+r)[:,:,None])
        return total
    if k=='port2':
        # Lower bound: paths through two planar air/glass interfaces, no internal return.
        # Map outgoing slope t=tan(theta) to source radius r(t) by Snell, integrate
        # projected solid angle dA * t / (r r' (1+t²)²). Quadrature over the square.
        q,w=np.polynomial.legendre.leggauss(24)
        total=0.
        for a,i in zip(.8*q,.8*w):
            for b,j in zip(.8*q,.8*w):
                r=np.hypot(x-a,y-b)
                t=r/2
                for _ in range(5):
                    g=np.sqrt(2.25+1.25*t*t)
                    J=1.8+.2*2.25/g**3
                    t-=(1.8*t+.2*t/g-r)/J
                F=.5*(((1-g)/(1+g))**2+((2.25-g)/(2.25+g))**2)
                total+=i*j*(1-F)**2*t/(r*J*(1+t*t)**2)
        return total*.02/pi
    if k=='cornell': return sum(load(work/f'cornell-{seed}.f32',64,64) for seed in (233,9941))/2
    if k=='clearChannel': return np.array([1,0,0])
    return dict(gray=.18,clamp100=100).get(k,1.)

def width(a):
    y=a.mean((0,2))
    return np.interp(.9,y,np.arange(len(y)))-np.interp(.1,y,np.arange(len(y)))
def meanerr(a,b): return 100*(np.mean(a)/np.mean(b)-1)
def nrmse(a,b): return 100*np.sqrt(np.mean((a-b)**2)/np.mean(b**2))

def metrics(path, *, selected=None, cornell_pair=None, port_control=None):
    d=json.loads((path/'inputs.json').read_text())
    logs=[json.loads(x) for x in (path/'data.jsonl').read_text().splitlines()]
    assert {x['name'] for x in logs if 'name' in x}==set(d['cases']), path
    out=[]; imgs={}; spikes=0; bad=0; neg=0
    def add(k,x,lim,unit='%',note=''):
        out.append(dict(run=path.parent.name,branch=path.name,check=k,value=float(x),limit=lim,
                        unit=unit,passed=bool(abs(x)<=lim),note=note))
    for k,c in d['cases'].items():
        if selected is not None and k not in selected: continue
        a=load(path/(k+'.f32'),c['h'],c['w'])
        bad+=(~np.isfinite(a)).sum()
        neg+=(a< -1e-6).sum()
        m=np.mean(a,axis=-1)
        median=median_filter(m,size=3)
        # A local outlier must also be isolated. Ignore flat black-border quantization.
        mask=(m>8*median)&(m>np.mean(m)*2)&(m>1e-4)
        from scipy.ndimage import convolve
        spikes+=(mask&(convolve(mask.astype(int),np.ones((3,3),int),mode='constant')==1)).sum()
        imgs[k]=a
    add('nonfinite',bad,0,'channels')
    add('negative',neg,0,'channels')
    add('isolated',spikes,0,'pixels')
    for m in sorted(set(t['brdf'] for t in logs if 'brdf' in t)):
        rows=[t for t in logs if t.get('brdf')==m]
        add('recip_'+m,max(np.max(200*np.abs(np.subtract(t['f'],t['rev']))/np.maximum(1e-8,np.add(t['f'],t['rev']))) for t in rows),.1)
    if cornell_pair is not None: imgs['cornell']=cornell_pair[0]
    for key,a in imgs.items():
        k,_,suffix=key.partition('_')
        if k in ('bounce','tinybounce'):
            other=key.replace('bounce','direct')
            if other in imgs: add(key.replace('bounce','virtual'),meanerr(a-imgs[other],truth(k.replace('bounce','virtual'))),5)
        elif k in ('direct','tinydirect'): continue
        elif k=='port60':
            ref60=sharp60 if port_control is None else port_control
            assert ref60 is not None, 'need three independent port60 controls'
            add(key,meanerr(a,ref60),5,note='sharp+delta 3x512, empirical')
        elif k.startswith('meter') or k.startswith('milli'):
            # Uniform disk edge spread, projected aperture radius in pixels.
            r=128*100/36*.05*abs(1/2-1/int(k[-1]))
            u=brentq(lambda x:(math.asin(x)+x*math.sqrt(1-x*x))/pi-.4,0,1)
            add(key,width(a)-2*r*u,1.5 if not r else .75,'px',f'width {width(a):.4f}, ideal {2*r*u:.4f}')
        elif k=='clearChannel': add(key,np.max(abs(a.mean((0,1))-truth(k))),.005,'linear')
        elif k=='cornell':
            b=truth(k) if cornell_pair is None else cornell_pair[1]
            add(key,meanerr(a,b),2)
            add(key+'_nrmse',nrmse(a,b),6)
            add(key+'_channel',np.max(abs(a.mean((0,1))/b.mean((0,1))-1))*100,3)
            add(key+'_tiles',max(abs(meanerr(a[i:i+16,j:j+16],b[i:i+16,j:j+16])) for i in range(0,64,16) for j in range(0,64,16)),6)
        elif k in ('box','absorber','flight','area','scatter','beer','di16','di17','di32','di65'):
            b=point_sum(d['cases'][key]) if k.startswith('di') else truth(k)
            add(key,meanerr(a,b),1)
            if np.ndim(b)==3: add(key+'_channel',np.max(abs(a.mean((0,1))/b.mean((0,1))-1))*100,1.5)
        elif k=='port2': add(key,meanerr(a,truth(k)),5,note='first transmission, neglects positive higher orders')
        else: add(key,meanerr(a,truth(k)),2 if k=='roughglass' else 1)
    return out

def save(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
sharp_paths=sorted((work/'sharp/renderer-caustics').glob('port60_*.f32'))
sharp60=np.mean([load(p,40,40) for p in sharp_paths],axis=0) if len(sharp_paths)==3 else None
if __name__=='__main__':
    rows=[]
    for folder in sorted(work.glob('*/*/inputs.json')):
        p=folder.parent
        if (p/'data.jsonl').exists():
            rows+=metrics(p)
    save(work/'checks.csv',rows)
    for r in rows:
        if r['run']=='heads' and r['branch']=='renderer-core': print(r['check'],round(r['value'],5),r['passed'],r['note'])

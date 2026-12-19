"""Aligned evidence panels, generated from linear float arrays and decoded RGB."""
from analysis import *
from PIL import Image,ImageDraw,ImageFont
import os
dest=Path(os.getenv('PHYS_OUT','.audit/figures'))
dest.mkdir(exist_ok=True,parents=True)
def font(size,bold=False):
    try:return ImageFont.truetype('/System/Library/Fonts/HelveticaNeue.ttc',size,index=1 if bold else 0)
    except OSError:return ImageFont.truetype('DejaVuSans.ttf',size)
def rgb(a,s=1,gamma=2.2):
    a=np.asarray(a)
    if a.ndim==2:a=np.repeat(a[...,None],3,axis=2)
    return Image.fromarray(np.rint(255*np.clip(a/s,0,1)**(1/gamma)).astype('u1'))
def layout(filename,title,sub,rows,width=342):
    gap=18
    cols=len(rows[0])
    heights=[round(r[0][0].height*width/r[0][0].width) for r in rows]
    W=cols*(width+gap)+gap
    H=104+sum(h+73 for h in heights)
    canvas=Image.new('RGB',(W,H),'#101921')
    g=ImageDraw.Draw(canvas)
    g.text((gap,16),title,font=font(29,True),fill='#fafafa')
    g.text((gap,56),sub,font=font(18),fill='#b1c6d4')
    y=90
    for row,h in zip(rows,heights):
        for i,(im,label,metric) in enumerate(row):
            x=gap+i*(width+gap)
            canvas.paste(im.resize((width,h),Image.Resampling.NEAREST),(x,y))
            g.text((x,y+h+9),label,font=font(19,True),fill='#ffffff')
            g.text((x,y+h+35),metric,font=font(17),fill='#85dfcd')
        y+=h+73
    canvas.save(dest/(filename+'.png'))
def get(k,path='heads/renderer-core'):
    c=base[k.split('_')[0]]
    return load(work/path/(k+'.f32'),c['h'],c['w'])
def cornell():
    ref=truth('cornell')
    nb=get('cornell')
    row=[(rgb(v,.5),label,metric) for v,label,metric in [(ref,'Cycles CPU','2 x 2048 spp / mean 0.11120'),(nb,'Metal / 512 spp','Mean -0.042% vs Cycles'),(abs(nb-ref)*8,'Absolute error x8','NRMSE 2.157%')]]
    row2=[]
    for name,label in [('fixed','Fixed / 160 spp'),('r48raw','Adaptive / cap 160'),('r48','Adaptive + OIDN Quality')]:
        a=get('cornell_17431',name+'/renderer-core')
        row2.append((rgb(abs(a-ref)*8,.5),label+' / error x8',f'NRMSE {nrmse(a,ref):.2f}%'))
    layout('cornell','01     Cornell box     /     indirect diffuse light','64 x 64  |  Same linear exposure and gamma 2.2  |  Reference average, no denoising  |  Seed 17431',[row,row2])
def fixes():
    rows=[]
    for k,label in [('matched','Equal indices'),('clearChannel','Fog at infinity'),('millimeters1','Focus at 1 m')]:
        a=get(k);b=get(k,'metal/fixed-core')
        if k=='millimeters1':
            ref=get('meters1')
            vals=[ref,a,b]
            vals=[v[:,40:88] for v in vals]
            detail=['Metres / 12.324 px','mm / 1.307 px','mm / 12.324 px']
        else:
            ref=np.ones_like(a)*truth(k)
            vals=[v[8:16] for v in (ref,a,b)]
            detail=['Ideal / 1.000','Before / 0.346','After / 1.000'] if k=='matched' else ['Ideal / (1, 0, 0)','Before / black','After / (1, 0, 0)']
        rows.append([(rgb(v,1,1),label if i==0 else ['','Original Metal','Patched Metal'][i],detail[i]) for i,v in enumerate(vals)])
    layout('fixes','02     Three independent regressions     /     before and after','Linear RGB  |  Matched IOR and fog show central strips  |  Lens shows the central 48 pixels',rows)
def caustics():
    def v(name,suf=''): return get('bounce'+suf,name)-get('direct'+suf,name)
    r1=[(rgb(a,.035),title,metric) for a,title,metric in [
        (truth('virtual'),'Analytic / clipped virtual light','100% of predicted energy'),
        (v('heads/renderer-core'),'Default / 512 spp','-38.10%'),
        (np.mean([v('sharp/renderer-caustics','_'+str(s)) for s in (17431,69061,91387)],0),'Sharp + delta / 3 x 512 spp','+0.28%')]]
    def tiny(name):
        return load(work/name/'renderer-caustics/tinybounce_69061.f32',32,64)-load(work/name/'renderer-caustics/tinydirect_69061.f32',32,64)
    r2=[(rgb(a,.035),title,metric) for a,title,metric in [
        (truth('tinyvirtual'),'Analytic / 20x smaller side','Same total emitter power'),
        (tiny('needle'),'Default / 128 spp','-38.99%'),
        (tiny('needleSharp'),'Sharp + delta / 128 spp','+97.94% in seed 69061')]]
    layout('caustics','03     Reflected light     /     bias and variance','Mirror minus black wall  |  Both rows clip at 0.035 for display  |  Metrics use unclipped linear RGB',[r1,r2])
    ref=truth('port2')
    cols=[(ref,'First transmission','Snell + unpolarized Fresnel'),
        (get('port2'),'Default / 512 spp','Against the first transmission'),
        (get('port2_17431','sharp/renderer-caustics'),'Sharp + delta / 512 spp','Reference includes returns'),
        (get('port2_17431','cascade2/renderer-caustics'),'Cascade / 160 spp','Grid 256 / sigma 1.0 cell')]
    row=[(rgb(a,.006,1),title,(f'{meanerr(a,ref):+.2f}% vs first term' if i else metric)) for i,(a,title,metric) in enumerate(cols)]
    layout('glass','04     Light through planar glass     /     two interfaces','Linear scale 0 to 0.006  |  2% diffuse receiver  |  First transmission is a lower bound  |  Seed 17431',[row],288)
def motion():
    rows=[]
    for n,i,tag in [('video-denoise',8,'Temporal'),('video-10x',3,'Radius 16'),('radius0',3,'Radius 0')]:
        ref=movie(n,'reference')[i];a=movie(n,'candidate')[i];b=movie(n,'still')[i]
        row=[(rgb(v,255,1),title,metric) for v,title,metric in [
            (ref,f'F{i:02d}  /  reference','256 spp / independent seed'),
            (b,'Still / 64 spp',f'{20*np.log10(255/rms(b-ref)):.2f} dB'),
            (a,tag,f'{20*np.log10(255/rms(a-ref)):.2f} dB'),
            (abs(a-ref)*4,'Absolute error x4','Candidate vs reference')]]
        rows.append(row)
    layout('motion','05     Moving blocker     /     temporal reuse','192 x 128  |  Native RGB, nearest enlargement  |  Rows 2 and 3 vary only the requested radius  |  Before any external fallback',rows,304)

def sensitivity():
    def heat(d):
        # Blue for negative residuals, amber for positive. Neutral grey at zero.
        t=np.abs(d/.1).clip(0,1)[...,None]
        c=np.where((d<0)[...,None],np.array([40,126,255]),np.array([249,143,34]))
        return Image.fromarray(np.rint(48*(1-t)+c*t).astype('u1'))
    panels=[]
    for tag,title in [('scaleBeauty','DIM 4'),('noDimBeauty','DIM 0')]:
        row=[]
        folder=work/tag/'renderer-core'
        cases=json.loads((folder/'inputs.json').read_text())['cases']
        for a in [69,71]:
            key=f'di32_w192a{a}_17431'
            b=point_sum(cases[key])
            x=load(folder/(key+'.f32'),192,192)
            err=100*(x.mean((0,1))/b.mean((0,1))-1)
            row.append((heat(x[...,2]/b[...,2]-1),f'{title}   /   albedo 0.{a}',f'B {err[2]:+.3f}%     R {err[0]:+.3f}%'))
        panels.extend(row)
    layout('sensitivity','06     Dark pilot     /     same expected radiance at two albedos',
           'Blue channel residual  |  Blue = deficit, amber = surplus, grey = zero  |  Map clips at +/-10%  |  Seed 17431',[panels],288)
    rows=[]
    for tag,name in [('clampOnly','Clamp on / blur off'),('blurOnly','Clamp off / blur on')]:
        v=get('clamp100_17431',tag+'/production-scenes-prepared')
        rows.append((rgb(v[8:16],100,1),name,f'Mean {v.mean():.3f} / 100'))
    v=get('clamp100')
    rows.insert(0,(rgb(np.ones_like(v[8:16]),1,1),'Expected / IOR 1.5','Mean 100.000 / 100'))
    layout('clamp','07     Glass in bright light     /     independent controls',
           'Linear light divided by 100  |  No tone mapping  |  Same production entry point, 512 spp, seed 17431',[rows])
    logs=[json.loads(l) for l in (work/'heads/renderer-core/data.jsonl').read_text().splitlines()]
    img=Image.new('RGB',(1110,495),'#101921')
    draw=ImageDraw.Draw(img)
    def label(x,y,s,c='#ebf3fb',sz=19):draw.text((x,y),s,font=font(sz),fill=c)
    label(24,18,'08     BRDF reciprocity     /     swap the directions',sz=29)
    label(24,61,'CPU closure  |  Each bar pair shares a scale  |  Cosine removed  |  Relative gap = 2 | f - g | / (f + g)','#b1c6d4')
    for x,s in [(24,'Material'),(213,'Angles'),(370,'Forward  /  reverse'),(775,'BRDF values'),(985,'Gap')]:
        label(x,111,s,'#85dfcd')
    for i,(key,name) in enumerate([('metal','Metal'),('coat','Coat'),('dielectric','Dielectric'),('roughglass','Rough glass'),('diffuse','Diffuse')]):
        candidates=[r for r in logs if r.get('brdf')==key]
        def gap(r):
            a,b=r['f'][0],r['rev'][0]
            return 200*abs(a-b)/(a+b)
        r=max(candidates,key=gap)
        a,b=r['f'][0],r['rev'][0]
        y=158+63*i
        label(24,y,name)
        label(213,y,f"{r['a']:.0f} / {r['b']:.0f} deg")
        for j,(x,c) in enumerate([(a,'#85dfcd'),(b,'#e8b36c')]):
            draw.rectangle((370,y-4+18*j,370+350*x/max(a,b),y+7+18*j),fill=c)
            label(775,y-11+22*j,f'{x:.6f}',c)
        label(985,y,f'{gap(r):.3f}%',('#ffaf8f' if gap(r)>.1 else '#85dfcd'))
    img.save(dest/'reciprocity.png')

if __name__=='__main__':
    cornell()
    fixes()
    caustics()
    motion()
    sensitivity()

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
def get(k,path='latest/renderer-core'):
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
        (v('latest/renderer-core'),'Default / 512 spp','-38.10%'),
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
if __name__=='__main__':
    cornell();fixes();caustics();motion()

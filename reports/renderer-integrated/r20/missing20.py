"""At 1:1, show only actual surviving pixels. Loss of the shared reference forbids scoring."""
from panels20 import r,A,B,windows,sha,font,Image,ImageDraw,load,json,sys
def make(label):
    assert label in ('raceC','scanNeo')
    d=r/'evidence'/label
    m=load(d/'manifest.json')
    rec=load(d/'input.json')
    k=rec['scene']
    assert k in ('racing-car','scanlands') and rec['source']['sha256']==B['scenes'][k]['source']
    assert rec['owner']==m['owner'] and rec['tree']==load(r/'builds/progress.json')['tree']
    assert not (d/'reference-1.json').exists()
    source={p:h for p,_,h in m['files']}
    blocks=windows(k)
    dims=[h+45 for _,_,_,_,_,w,h in blocks]
    def labeltext(x,y,s,size=14,fill='#c9d0dc'):
        pen.text((x,y),s,fill=fill,font=font(size))
    panel=Image.new('RGB',(1220,85+sum(dims)*2+40),'#131b27')
    pen=ImageDraw.Draw(panel)
    labeltext(18,9,k+'   /   '+str(m['owner'])+'   /   Native pixels, 100%   /   NO SCORE   /   Incomplete reference',20,'#ffbe7a')
    for j,t in enumerate(('Linear mean reference','Cycles 32',('Neo cold frame only' if label=='scanNeo' else 'Neo (instrumented)'),'Reference error')):
        labeltext(18+302*j,46,t,16,'#8be7cd')
    top=80;retained={}
    for i,seed in enumerate(A['seeds'],1):
        def view(f):
            if f not in source:return None
            assert sha(d/f)==source[f]
            img=Image.open(d/f).convert('RGB')
            assert list(img.size)==B['scenes'][k]['res']
            retained[f]=source[f]
            return img
        columns=(None,view(f'cycles{i}/32-{seed}.png'),view(f'post{i}/0.png' if label=='scanNeo' else f'post{i}/2.png'),None)
        for (track,g,name,x,y,w,h),delta in zip(blocks,dims):
            labeltext(18,top,f'{seed}   /   {track}   /   {name}   /   {x}, {y}   /   {w} x {h}')
            for j,src in enumerate(columns):
                xx,yy=18+j*302,top+23
                assert w<=295
                if src is not None:panel.paste(src.crop((x,y,x+w,y+h)),(xx,yy))
                else:
                    pen.rectangle((xx,yy,xx+w-1,yy+h-1),fill='#202c40')
                    labeltext(xx+9,yy+7,'Unavailable' if j!=3 else 'Not scored',12,'#a0b1cd')
            top+=delta
        top+=12
    dest=r/f'unpaired-{label}.png'
    panel.save(dest)
    doc=dict(label=label,ticket=m['owner'],seeds=A['seeds'],scene=k,gate=None,reason='no common linear reference',frames=retained,chart=sha(dest),boxes=blocks)
    dest.with_suffix('.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(k,len(blocks),len(retained),dest.stat().st_size)
if __name__=='__main__':
    for lab in sys.argv[1:]:make(lab)

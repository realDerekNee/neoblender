"""Only place native benchmark crops on the grid. Verify every saved RGB value."""
from detail import *
def face(size,bold=False):
 for f in ['/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf','DejaVuSans'+('-Bold' if bold else '')+'.ttf']:
  try:return ImageFont.truetype(f,size)
  except OSError:pass
 return ImageFont.load_default()
def contact(base,target,labels,out):
 core=Path(base);path=Path(target);out=Path(out)
 controls=['8192 spp reference','Cycles · 32 cap']
 def png(f):return next(f.glob('*.png'))
 saved=[];seedset=sorted(set(int(f.name.split('-')[-1])for f in path.glob('A*')if f.is_dir()))
 for seed in seedset:
  groups=[sorted(path.glob(k+'*-'+str(seed)))for k,v in labels]
  assert all(group for group in groups)
  repeats=1 if all(len(set(sha(png(folder))for folder in group))==1 for group in groups)else len(groups[0])
  for j in range(repeats):
   title=controls+[v for k,v in labels]
   inputs=[core/'speaker_light.png',png(path/'cy-0')]+[png(group[j]) for group in groups]
   originals=[Image.open(p).convert('RGB')for p in inputs]
   widths=376
   full=Image.new('RGB',(132+widths*len(inputs),103+sum(v-y+34 for x,y,u,v in boxes.values())),'#141b23')
   pen=ImageDraw.Draw(full)
   pen.text((18,12),f'Speaker   /   seed {seed}      (Cycles 0)       ·       Native AgX output       ·       100%     /     1 image pixel per file pixel',font=face(19,True),fill='#e3edf9')
   for q,t in enumerate(title):
    pen.text((132+q*widths+widths//2,65),t,anchor='mm',fill='#9dd8ff',font=face(17,True))
   top=86;checks=[]
   for i,(name,rect) in enumerate(boxes.items()):
    x,y,u,v=rect
    if i%2==0:pen.rectangle((0,top,full.width,top+v-y+33),fill='#1c2631')
    pen.text((13,top+(v-y)//2+4),name,fill='#d3e1ee',font=face(15,True))
    pen.text((13,top+(v-y)//2+24),f'{u-x} x {v-y}',fill='#98aabd',font=face(13))
    for col,raw in enumerate(originals):
     pos=(132+col*widths+(widths-u+x)//2,top+17)
     full.paste(raw.crop(rect),pos)
     checks.append((col,name,rect,(*pos,pos[0]+u-x,pos[1]+v-y)))
    top+=v-y+34
   name=out.with_name(out.name+'-'+str(seed)+('' if repeats==1 else '-'+str(j))+'.png')
   full.save(name)
   with Image.open(name)as shown:
    for col,k,r,c in checks:
     assert originals[col].crop(r).tobytes()==shown.crop(c).tobytes()
     saved.append(dict(chart=name.name,box=k,source=str(inputs[col].relative_to(core)),digest=sha(inputs[col]),original=str(r),placed=str(c),byte_exact=True))
   print(name.name,full.size,len(checks))
 writecsv(out.with_name(out.name+'-audit.csv'),saved)
if __name__=='__main__':
 contact(*sys.argv[1:3],[x.split('=',1)for x in sys.argv[4:]],sys.argv[3])

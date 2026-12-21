"""Plot measured scalar CSV series. No film pixels or image inputs."""
from pathlib import Path
import csv,statistics,functools,sys
from PIL import Image,ImageDraw,ImageFont
j=Path(__file__).resolve().parent
def rows(key):
    with (j/"evidence"/(key+".csv")).open() as f:return list(csv.DictReader(f))
def mean(key,k,**test):
    return statistics.mean(float(r[k]) for r in rows(key) if all(r[i]==str(v) for i,v in test.items()))
def light(k):return mean("cycles-light","mean",layer="Combined",name=k)
def loss(k):return mean("tag",k,test="fixed")-mean("tag",k,test="early")
w,h,s=1100,552,2
img=Image.new("RGB",(s*w,s*h),"#fafaf7")
g=ImageDraw.Draw(img)
ink="#152f3d";faint="#526773";green="#007c73";orange="#b54c24";line="#d7dedc"
@functools.lru_cache(None)
def face(size,bold):return ImageFont.truetype("/System/Library/Fonts/STHeiti "+("Medium" if bold else "Light")+".ttc",s*size,index=1)
def t(x,y,text,size=15,color=ink,b=False,align="l"):
    g.text((s*x,s*y),text,font=face(size,b),anchor=align+"m",fill=color)
def stroke(x,y,x2,y2,c=line,b=1):
    g.line((s*x,s*y,s*x2,s*y2),fill=c,width=round(s*b))
def dot(x,y,c,r=4):
    g.ellipse((s*(x-r),s*(y-r),s*(x+r),s*(y+r)),fill=c)
t(35,33,"香水瓶内暗部  /  提前停采漏掉了哪些光？",25,ink,True)
t(1064,35,"556902f7    ·    Mac Studio    ·    4,071 像素",15,faint,False,"r")
stroke(35,67,1065,67,ink,1.4)
t(35,100,"能量按透射次数分组",20,ink,True)
t(563,100,"推迟首次检查后，暗部能量逐渐恢复",20,ink,True)
dot(41,141,green,5);t(55,141,"Cycles 暗部能量占比",14,green)
dot(251,141,orange,5);t(265,141,"冻结版缺失能量占比",14,orange)
for row,(k,m,label) in enumerate([("t4","T4","4 次"),("t6","T6","6 次"),("t8","T7plus","8 次")]):
    y=202+row*86
    t(36,y,label,17,ink,True)
    for i,(a,col) in enumerate([(100*light(k)/light("stock"),green),(100*loss(m)/loss("total"),orange)]):
        v=y-12+24*i
        stroke(102,v,102+6.4*a,v,col,12)
        t(115+6.4*a,v,f"{a:.2f}%",15,col,True)
t(35,448,"缺失能量按固定 320 与自适应 320 的差额计算。",14,faint)
t(35,471,"8 次组由逐次散射记录核验，其余微量路径未画出。",14,faint)
stroke(526,89,526,478)
t(563,141,"相对 8,192 样本参考的能量  /  上限 320",14,faint)
px=lambda k:617+(k-16)*418/304
py=lambda q:420-2.25*q
for val in [0,25,50,75,100]:
    y=py(val)
    stroke(614,y,1049,y,green if val==100 else line)
    t(604,y,f"{val}%",13,faint,False,"r")
pts=[]
for first in [16,32,64,96,128,192,256,320]:
    a=[100+float(r["bias"]) for r in rows("curves") if int(r["spp"])==320 and
         ((first==16 and r["test"]=="early") or (r["test"]=="floor" and int(r["minimum"])==first-16 and first>16))]
    assert len(a)==8
    x=px(first);y=py(statistics.mean(a))
    stroke(x,py(min(a)),x,py(max(a)),"#d9a78c",2)
    for m in [min(a),max(a)]:stroke(x-3,py(m),x+3,py(m),"#d9a78c",1.5)
    if pts:stroke(*pts[-1],x,y,orange,2.2)
    dot(x,y,orange)
    pts.append((x,y))
    if first!=32:t(x,440,str(first),13,faint,False,"m")
    if first in (16,96,320):
        t(x+(14 if first<320 else 0),y+(18 if first<320 else -24),f"{statistics.mean(a):.1f}%",15,orange,True,"l" if first<320 else "r")
t(830,470,"首次检查的样本数，竖线为 8 颗种子的范围",14,faint,False,"m")
stroke(35,493,1065,493)
t(35,520,"固定 320 样本恢复了区域均值。按种子平均，仍有约 43% 的像素没采到强光，不能凭均值判定成片通过。",16,ink,True)
img.save(j/"evidence"/"energy.png",optimize=True)
if sys.argv[1:]:
    img.resize((w,h),Image.Resampling.LANCZOS).save(sys.argv[1])

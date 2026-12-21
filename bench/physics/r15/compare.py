"""Lossless integer-repeat inspection boards from measured RGB buffers. No interpolation."""
from build import J,E,get,save,sha
from PIL import Image,ImageFont,ImageDraw
import numpy as np, functools
REGIONS={"dark":("瓶内暗部",619,393,678,462),"right":("右侧亮边",710,304,775,475),"reflection":("底部倒影",495,525,785,720)}
HERE=J/"comparisons"
@functools.lru_cache(None)
def font(size,bold):
    return ImageFont.truetype("/System/Library/Fonts/STHeiti "+("Medium" if bold else "Light")+".ttc",size,index=1)
def make(ticket,key):
    a=[r for r in get(E/"results.json") if r["ticket"]==ticket]
    z=np.load(E/"regions.npz",allow_pickle=False)
    m,keycap={"primary":("同预算",320),"fresh":("新种子复验",320),"high":("加样对照",640)}[ticket]
    guards=[r for r in a if r["label"]=="guard"]
    cols=["参考 · 8192","Cycles · 512"]+(["冻结 · 320"] if ticket!="high" else [])+["候选 · "+str(keycap)]
    region,x1,y1,x2,y2=REGIONS[key]
    w=2*(x2-x1); h=2*(y2-y1)
    cw=max(176,w+16)
    H=137+len(guards)*(h+55)+43
    W=cw*len(cols)+122
    im=Image.new("RGB",(W,H),"#f7f8f8")
    p=ImageDraw.Draw(im)
    ink="#1a2b33"; soft="#435c66";teal="#00665f"
    def put(x,y,txt,size=15,c=ink,bold=False,anchor="lm"):
        p.text((x,y),txt,font=font(size,bold),anchor=anchor,fill=c)
    put(18,29,"香水  /  "+region+"  ·  200%",24,ink,True)
    put(W-20,29,m+"     FIFO "+str(get(E/(ticket+".json"))[0]["owner"]),16,soft,False,"rm")
    put(19,62,f"原图 1280 × 720     x [{x1}, {x2})    y [{y1}, {y2})     每个像素重复 2 × 2 次，未插值",15,soft)
    p.line((18,84,W-18,84),fill="#8ea5ad")
    put(18,108,"种子",15,soft)
    for i,cap in enumerate(cols):
        put(105+cw*i+cw//2,108,cap,17,teal if i==len(cols)-1 else ink,True,"mm")
    boxes=[]
    for j,guard in enumerate(guards):
        y=132+j*(h+55)
        seed=guard["seed"]
        put(18,y+h//2,str(seed),16,ink,True)
        targets=[None,a[0]]
        if ticket!="high":targets.append(next(i for i in a if i["label"]=="base" and i["seed"]==seed))
        targets.append(guard)
        for i,row in enumerate(targets):
            tag=row["tag"] if row else "ref"
            k="png_"+tag+"_"+key
            block=np.repeat(np.repeat(z[k],2,axis=0),2,axis=1)
            x=105+cw*i+(cw-w)//2
            assert block.shape==(h,w,3) and block.dtype==np.uint8
            im.paste(Image.fromarray(block),(x,y))
            boxes.append(dict(key=k,xywh=[x,y,w,h]))
            val="AgX" if not row else f"{row[key]['bias_pct']:+.2f}%    /    {row[key]['display_mae']:.2f}"
            put(x+w//2,y+h+18,val,14,teal if row is guard else soft,False,"mm")
        p.line((18,y+h+40,W-18,y+h+40),fill="#cedadc")
    put(18,H-24,"下方为区域线性能量偏差 / 显示图 RGB 平均绝对差（8 位色阶）。首列是同一张高样本参考。",14,soft)
    path=HERE/(ticket+"-"+key+".png")
    im.save(path,optimize=True)
    check=np.asarray(Image.open(path))
    for r in boxes:
        x,y,w,h=r['xywh']
        assert np.array_equal(check[y:y+h,x:x+w],np.repeat(np.repeat(z[r['key']],2,axis=0),2,axis=1))
    return dict(file=path.name,digest=sha(path),boxes=boxes)
if __name__=="__main__":
    HERE.mkdir(exist_ok=True)
    save(E/"boards.json",[make(set_,k) for set_ in ("primary","high","fresh") for k in REGIONS])

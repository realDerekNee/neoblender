"""Plot the linear float evidence with a shared per-row display transform."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from paired import SEEDS, accept, np


def font(size, bold=False):
    for name in ("/System/Library/Fonts/Supplemental/Arial"+(" Bold" if bold else "")+".ttf",
                 "DejaVuSans"+("-Bold" if bold else "")+".ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def mean(shard, name, v):
    return np.mean([accept.rgb(shard,f"{name}_{i*10007}_{seed}",v)
                    for seed in SEEDS for i in range(4 if "travel" in v else 1)], axis=0)


def tile(a, white, width):
    # sRGB after a shared soft shoulder. Never grade the display image.
    a = np.maximum(a / white, 0)
    t = a/(a+.35)
    srgb = np.where(t<=.0031308, 12.92*t, 1.055*t**(1/2.4)-.055)
    im = Image.fromarray(np.rint(255*srgb).clip(0,255).astype('uint8'))
    return im.resize((width,width),Image.Resampling.NEAREST)


def sheet(shard, out, before, after, names, title="Paired regressions", *, product=False):
    data = json.loads((shard/"recipes.json").read_text())
    scores = {b:json.loads((shard/b/"scores.json").read_text()) for b in (before,after)}
    side, left, step = 192, 252, 214
    canvas = Image.new("RGB",(left+step*5+12,176+256*len(names)+60),"#10151d")
    draw = ImageDraw.Draw(canvas)
    def label(x,y,text,size=19,ink="#d6e3ee",bold=False):
        draw.text((x,y),text,fill=ink,font=font(size,bold))
    profile = "PRODUCT" if product else "PHYSICS"
    label(30,24,f"NEOBLENDER    /    {profile}    +    CYCLES",16,"#69d8c4",True)
    label(30,54,title,37,"#ffffff",True)
    label(30,108,"Energy and NRMSE measured in linear RGB, two seeds. One exposure per row. Residuals show absolute RGB differences.",18)
    for i,text in enumerate(("Cycles", "Before", "After", "Before error  ×4", "After error  ×4")):
        label(left+i*step,144,text,19,"#d6e3ee",True)
    for j, (name, title) in enumerate(names.items()):
        v = data[name]
        y = 176+j*256
        images = [mean(shard/d,name,v) for d in ("",before,after)]
        white = max(np.quantile(images[0],.99),images[0].mean(),1e-6)
        images += [4*np.abs(a-images[0]) for a in images[1:]]
        for i,a in enumerate(images):
            canvas.paste(tile(a,white,side),(left+i*step,y))
        label(30,y+10,f"{j+1:02d}  /  {name}",16,"#69d8c4",True)
        for line, text in enumerate(title.split("|")):
            label(30,y+49+26*line,text,21,"#ffffff",True)
        label(30,y+143,f"{v['w']} × {v['h']}   ·   {v['spp']} spp / seed",16)
        label(30,y+169,v["units"],16)
        for i,b in enumerate((before,after)):
            r = scores[b][name]
            ok = r["passed"] and r["spatial_passed"]
            color = "#69d8c4" if ok else "#ffb084"
            digits = 4 if abs(abs(r.get("delta_pct",0))-2) < .01 else 2
            delta = f"Energy  {r['delta_pct']:+.{digits}f}%" if "delta_pct" in r else "Black film"
            err = f"NRMSE  {r['nrmse_pct']:.2f}%" if "nrmse_pct" in r else "Unscored"
            label(left+(i+1)*step,y+201,delta,17,color,True)
            label(left+(i+3)*step,y+201,err,17,color,True)
        draw.line((30,y+236,canvas.width-34,y+236),fill="#34414d",width=1)
    footer = ("Energy ±2%    /    NRMSE 6%    /    Clip gap 1 pp    /    Indirect clamp 10, glossy filter 1, no denoising"
              if product else "Energy tolerance ±2%    /    NRMSE limit 6%    /    No denoising, adaptive sampling, clamping or glossy filtering")
    label(30,canvas.height-50,footer,17)
    canvas.save(out)


CAPTIONS = {
    "wide_sun":"Wide sun|120 degrees",
    "sun_mirror":"Mirror|finite sun",
    "point_mirror":"Mirror|finite point",
    "near_point":"Point light|diffuse control",
    "subpixel":"Tiny area light|0.5 mm at 4 m",
    "pin":"Area control|2 mm at 4 m",
    "macro":"Macro lens|close focus",
    "emit_mix":"Mesh emitter|20% coverage",
    "stripe":"HDR rotation|half a texel",
    "polar":"HDR sampling|two rows",
    "rgbe":"RGBE red|channel bias",
    "mist_millimeters":"Thin fog|millimetre scene",
    "mist_meters":"Thin fog|metre control",
}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("shard",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("after")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for name,group,title in (("lighting",list(CAPTIONS)[:6],"Light transport"),
                             ("world",list(CAPTIONS)[6:],"Materials, optics and the environment")):
        sheet(args.shard,args.out/(name+".png"),"before",args.after,{k:CAPTIONS[k] for k in group},title)

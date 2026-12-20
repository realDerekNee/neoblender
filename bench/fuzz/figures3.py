"""Use raw RGB for the primary ray check and two-seed means for every plate."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from fuzz_figures import sheet, font, mean, tile
from paired import np, accept, SEEDS
from repeat import read


def grid(labels, rows, title, subtitle, out, linear=False, edition="03"):
    side, left, step = 206, 257, 230
    canvas=Image.new("RGB",(left+len(labels)*step+10,175+len(rows)*269),"#10151d")
    draw=ImageDraw.Draw(canvas)
    def label(x,y,t,size=18,color="#c2ceda",bold=False):
        draw.text((x,y),t,font=font(size,bold),fill=color)
    label(30,21,f"NEOBLENDER     /     DIFFERENTIAL RENDERING     /     {edition}",15,"#65dfc7",True)
    label(30,47,title,36,"white",True)
    label(30,96,subtitle)
    for i,head in enumerate(labels):
        label(left+i*step,133,head,19,"white",True)
    for j,(name,caption,images) in enumerate(rows):
        y=171+269*j
        label(30,y+6,name,17,"#65dfc7",True)
        for line,s in enumerate(caption.split("|")):
            label(30,y+43+line*29,s,19,"white",True)
        white=max(1e-6,float(np.quantile(images,.99)))
        for i,a in enumerate(images):
            x=left+i*step
            if linear:
                im=Image.fromarray(np.rint(a.clip(0,1)*255).astype("uint8")).resize((side,side),Image.Resampling.NEAREST)
            else:
                im=tile(a,white,side)
            canvas.paste(im,(x,y))
            draw.rectangle((x-1,y-1,x+side,y+side),outline="#526271")
            label(x,y+217,f"Mean  {a.mean():.5f}",17)
            if linear:
                label(x+137,y+217,f"{np.all(a==1.,-1).sum()} white",15,"#ffb980")
    canvas.save(out)


def diagonal(root,out,before,after):
    d=root/"diagonal"
    recipes=read(d/"metal/recipes.json")
    folders=[d/"cpu"/before,d/"metal"/before,d/"metal"/after,d/"metal"]
    caption=["Black quad|Original order","Black quad|Cyclic rotation",
             "Rough glass|Original order","Rough glass|Cyclic rotation"]
    rows=[(k,caption[i],[mean(folder,k,recipes[k]) for folder in folders]) for i,k in enumerate(sorted(recipes))]
    grid(["CPU reference","Metal before","Metal after","Cycles"],rows,
         "The missing half of a two-triangle plane",
         "Linear RGB, 12 × 12. White counts pixels at exactly 1.0 in all channels. The material model is held fixed across Metal runs.",
         out/"diagonal.png",True)


def materials(root,out,before,after,match):
    sheet(root/"material",out/"materials.png",before,match,{
        "exit_front_150_94_100":"Glass from inside|Reflection",
        "exit_back_150_94_100":"Glass from inside|Transmission",
        "r2048_meters":"Rough glass|Full scene",
        "min_r2048":"Rough glass|Reduced",
        "smooth_point":"Principled|Point source",
        "r9708":"Rough conductor|Full scene",
    },"Reference limits with directional Cycles shading")
    sheet(root/"product",out/"smooth.png",before,after,{
        "smooth_point":"Principled|Point source",
        "smooth_world":"Principled|Environment",
        "smooth_principled":"Principled|Combined",
    },"Product transport at zero roughness",product=True)
    if (root/"flux").exists():
        d=root/"flux"
        recipes=read(d/"recipes.json")
        rows=[(k,"Inside to outside|Glass, IOR 1.5|2,000 mm lens",
               [mean(d/b,k,recipes[k]) for b in ("",before,after,match)]) for k in ("exit_1","exit_16","exit_31")]
        grid(["Cycles","Metal before","Geometry fixed","Directional BSDF"],rows,
             "Separating intersection and shading errors",
             "Each row uses the same display exposure. The centre sample is the original long-lens failure.",
             out/"interface.png")


def product_scale(root,out):
    sheet(root/"scale/product",out/"scale.png","release5","scaled",{
        "floor_meters":"One triangle|Metres",
        "floor_inches":"One triangle|Inches",
        "floor_centimeters":"One triangle|Centimetres",
        "floor_millimeters":"One triangle|Millimetres",
        "r1785":"Original scene|Millimetres",
    },"One physical scene in four coordinate systems",product=True)


def fog(root,out):
    folders = [root/group/"shard-000000" for group in ("sun","zero","local")]
    recipes = [read(d/"recipes.json") for d in folders]
    rows = []
    for key, caption in [("previous_r47","Diffuse"),("previous_r2343","Metal"),
                         ("open_r2451","Coat"),("open_r7987","Principled")]:
        images = [mean(d/probe, key, r[key]) for d,r in zip(folders,recipes) for probe in ("","optics")]
        rows.append((key,caption+"|1,024 spp per seed",images))
    grid(["Sun · Cycles 1","Sun · Neo 1","Local · Cycles 0","Local · Neo 0",
          "Local · Cycles 1","Local · Neo 1"],rows,
         "A finite source makes the volume measurable",
         "0 and 1 denote the volume bounce budget. The sun is present in all six images. The last four add a local area light.",
         out/"fog.png")


def ports(d,out):
    cases=read(d/"plan.json")["cases"]
    def img(folder,k):
        return np.mean([accept.rgb(d/folder,n,cases[n]) for n in [f"{k}_{s}" for s in SEEDS]],axis=0)
    rows=[]
    for k in ("port2","port60"):
        target=img("",k)
        a=img("shortgap",k)
        b=img("optics",k)
        rows.append((k,"16,384 spp|Two seeds",[target,a,b,4*np.abs(a-target),4*np.abs(b-target)]))
    grid(["Cycles","Reference","Directional","Ref. error  ×4","Dir. error  ×4"],rows,
         "Small openings at higher sample counts",
         "All five panels share the same display exposure per row. Errors are absolute linear differences.",out/"ports.png")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--after",default="guarded")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    diagonal(a.root/"confirm",a.out,"shortgap",a.after)
    materials(a.root/"confirm",a.out,"shortgap",a.after,"match")
    ports(a.root/"ports",a.out)
    fog(a.root/"fog",a.out)
    product_scale(a.root,a.out)

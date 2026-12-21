"""Build an audit sheet from already exported RGB8 films, no transformation of the samples."""
from contact import *

root, report = map(Path, sys.argv[1:3])
with (report / "matched.csv").open() as f:
    data = list(csv.DictReader(f))

rows = []
for seed in spec["seeds"] + spec["holdout"]:
    group = [a for a in data if int(a["seed"]) == seed]
    a, b, c, d = sorted(group, key=lambda q: q["arm"])
    assert a["features"] == "0000" and d["features"] == "1111"
    where = root / a["batch"] / "s" / str(seed) / "s" / "display"
    names = ["reference", "cycles-" + str(seed), "A-" + str(seed), "D-" + str(seed)]
    files = [where / (name + ".png") for name in names]
    assert [sha(p) for p in files] == [a["ref_png"],a["cy_png"],a["neo_png"],d["neo_png"]]
    titles = ["Cycles reference / 8192", "Cycles / 32", "R22 default / 0.17", "R22 + R5 detail / 0.17"]
    with Image.open(files[0]) as ref:
        assert ref.mode == "RGB" and ref.size == (1280,720)
    originals = [Image.open(p).copy() for p in files]
    full = Image.new("RGB",(1636,103+sum(h-y+34 for _,y,_,h in boxes.values())),"#141b23")
    pen = ImageDraw.Draw(full)
    pen.text((18,12),f"Speaker   /   matched seed {seed}    ·    Uniform camera    ·    Original AgX pixels at 100%    ·    MacBook development only",
             fill="#e3edf9",font=face(19,True))
    for i,title in enumerate(titles):
        pen.text((132+376*i+188,65),title,anchor="mm",fill="#9dd8ff",font=face(17,True))
    top,checks=86,[]
    for i,(name,rect) in enumerate(boxes.items()):
        x,y,u,v=rect
        if i%2==0:
            pen.rectangle((0,top,full.width,top+v-y+33),fill="#1c2631")
        pen.text((13,top+(v-y)//2+4),name,fill="#d3e1ee",font=face(15,True))
        pen.text((13,top+(v-y)//2+24),f"{u-x} x {v-y}",fill="#98aabd",font=face(13))
        for col,raw in enumerate(originals):
            pos=(132+col*376+(376-u+x)//2,top+17)
            full.paste(raw.crop(rect),pos)
            checks.append((col,name,rect,(*pos,pos[0]+u-x,pos[1]+v-y)))
        top+=v-y+34
    dst = report / f"matched-{seed}.png"
    full.save(dst)
    with Image.open(dst) as shown:
        for col,k,r,placed in checks:
            assert originals[col].crop(r).tobytes()==shown.crop(placed).tobytes()
            rows.append(dict(chart=dst.name,box=k,source=str(files[col].relative_to(root)),digest=sha(files[col]),
                             original=str(r),placed=str(placed),byte_exact=True))
    print(dst.name,len(checks))
writecsv(report / "matched-audit.csv", rows)

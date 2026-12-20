"""Arrange the exact R10 viewing windows from current measurements at 200 percent."""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

d = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
trials = {"phone":"blindAdaptive","stage":"activeStageB","perfume":"activePerfume"}
with (d/"proof/blind-windows.csv").open() as f:
    regions = {(v["scene"],int(v["window"])):v for v in csv.DictReader(f)}
for window in (1,2):
    cmd = ["ffmpeg","-v","error","-y","-filter_complex_threads","1"]
    layers = []
    records = []
    for r, (scene,tag) in enumerate(trials.items()):
        v = regions[scene,window]
        x,y,w,h = (int(v[k]) for k in ("x","y","width","height"))
        for c, branch in enumerate(["ref0","base","edge","shaft"]):
            path = d/"images"/tag/(branch+".png")
            cmd.extend(["-threads","1","-i",str(path)])
            i=r*4+c
            layers.append(f"[{i}:v]format=rgb24,crop={w}:{h}:{x}:{y},scale={2*w}:{2*h}:flags=neighbor,format=rgb24[t{i}]")
            records.append((r,c,x,y,w,h,path))
        layers.append("".join(f"[t{i}]" for i in range(r*4,r*4+4))+f"hstack=inputs=4[r{r}]")
    layers.append("[r0][r1][r2]vstack=inputs=3[plate]")
    out = d/f"review-{window}-200.png"
    subprocess.run(cmd+["-filter_complex",";".join(layers),"-map","[plate]","-frames:v","1",
                         "-threads","1","-pix_fmt","rgb24",str(out)],check=True)
    with Image.open(out) as image:
        arr = np.asarray(image)
    for row,col,x,y,w,h,path in records:
        with Image.open(path) as original:
            source = np.asarray(original.convert("RGB"))[y:y+h,x:x+w]
        grid = arr[row*2*h:(row+1)*2*h,col*2*w:(col+1)*2*w]
        assert all(np.array_equal(grid[a::2,b::2],source) for a in range(2) for b in range(2))
    print(out.name,"12/12 pixel-exact tiles")

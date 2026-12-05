#!/usr/bin/env python3
"""Render captured frames on the same machine; keep per-case logs and timings.
Pillow is optional, used only for contact sheets. Requires resident Blender for Cycles."""
import argparse, json, os, re, subprocess, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument("--bin", type=Path, default=Path("target/release/neoblender"))
p.add_argument("--samples", type=int, default=12)
p.add_argument("--cycles-samples", type=int, default=12)
p.add_argument("--frame", type=int, default=0)
p.add_argument("--native-only", action="store_true")
a=p.parse_args()
root=a.root.resolve(); binary=a.bin.resolve()
env=os.environ.copy(); env.setdefault("NEOBLENDER_BLENDER_SOCKET", f"/tmp/nb-three-suite-{os.getpid()}.sock")
cases=json.loads((root/"captures.json").read_text()); results=[]
def call(case_dir, name, args):
    start=time.perf_counter()
    cp=subprocess.run([str(binary),*args],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (case_dir/(name+".log")).write_text(cp.stdout)
    pattern=r"in ([0-9.]+)ms \(trace ([0-9.]+)ms .*denoise ([0-9.]+)ms" if name=="native" else r"in ([0-9.]+)ms"
    matches=re.search(pattern,cp.stdout)
    result={"ok":cp.returncode==0, "wall_ms":1000*(time.perf_counter()-start)}
    if matches:
        result["render_ms"]=float(matches.group(1))
        if name=="native": result.update(trace_ms=float(matches.group(2)),denoise_ms=float(matches.group(3)))
    if cp.returncode: result["error"]=cp.stdout[-2000:]
    return result
try:
    for case in cases:
        if case["status"]!="captured": continue
        d=root/case["id"]; capture=str(d/"capture.json"); frame=str(a.frame)
        common=["render",capture,"--frame",frame]
        item={"id":case["id"]}
        item["native"]=call(d,"native",common+["--pathtrace",str(d/"native.png"),"-s",str(a.samples)])
        if not a.native_only:
            item["cycles"]=call(d,"cycles",common+["--cycles",str(d/"cycles.png"),"-s",str(a.cycles_samples)])
        results.append(item)
        (root/"renders.json").write_text(json.dumps(results,indent=2))
        print(case["id"],item,flush=True)
finally:
    if not a.native_only: subprocess.run([str(binary),"blender","shutdown"],env=env,stdout=subprocess.DEVNULL)
try:
    from PIL import Image, ImageDraw
    size=(320,240); rows=[]
    for item in results:
        d=root/item["id"]; frames=[d/"browser"/f"frame-{a.frame:05d}.png",d/"native.png",d/"cycles.png"]
        if not all(x.is_file() for x in frames): continue
        if (d/"three-gpu-pathtracer.png").is_file(): frames.append(d/"three-gpu-pathtracer.png")
        sheet=Image.new("RGB",(size[0]*len(frames),size[1]+30),(20,22,26)); draw=ImageDraw.Draw(sheet)
        headings=["Original WebGL","NeoBlender "+str(a.samples)+" spp","Cycles "+str(a.cycles_samples)+" spp","three-gpu-pathtracer 16 spp"]
        for i,f in enumerate(frames):
            im=Image.open(f).convert("RGB").resize(size)
            sheet.paste(im,(i*size[0],30)); draw.text((i*size[0]+8,8),headings[i],fill="white")
        sheet.save(d/"comparison.png")
        rows.append((item["id"],sheet.crop((0,0,960,270))))
    for start in range(0,len(rows),10):
        section=rows[start:start+10]; sheet=Image.new("RGB",(960,294*len(section)),(20,22,26)); draw=ImageDraw.Draw(sheet)
        for i,(name,row) in enumerate(section): draw.text((8,i*294+5),name,fill="white");sheet.paste(row,(0,i*294+24))
        sheet.save(root/f"comparison-{start//10+1:02d}.jpg",quality=92)
except ImportError: pass
if any(not v.get("ok") for item in results for k,v in item.items() if k in ("native","cycles")): raise SystemExit(1)

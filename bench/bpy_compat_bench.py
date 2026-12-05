#!/usr/bin/env python3
"""Offline corpus inventory and same-machine native-vs-resident Blender geometry/timing benchmark.

No LLM calls. Uses known local benchmark responses; writes all artifacts under --out.
Only the selected benchmark fixtures are sent to actual Blender, not arbitrary generated scripts.
"""
import argparse
import ast
import collections
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'bench/eval'))
from lib.glb import read_glb


def source(path):
    t = path.read_text()
    m = re.search(r'```(?:python|py)?\s*\n(.*?)```', t, re.S)
    return m.group(1) if m else t


def inventory(out):
    files = sorted(ROOT.glob('bench/eval/results/*/responses/*/*/bpy/*.md'))
    calls, unique, parsed = collections.Counter(), {}, 0
    for p in files:
        text = source(p)
        try: tree = ast.parse(text)
        except SyntaxError: continue
        parsed += 1
        unique.setdefault(text,str(p.relative_to(ROOT)))
        names = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)}
        calls.update(k for k in names if k.startswith(('bpy.', 'bmesh.')))
    def capture(item):
        text, path = item
        try:
            cp = subprocess.run([sys.executable,'-I',str(ROOT/'neoblender_bridge/compat.py')],input=text,capture_output=True,text=True,timeout=3)
            r=json.loads(cp.stdout)
            return (path,r['ok'],r.get('reason',''))
        except Exception as e: return (path,False,type(e).__name__)
    with ThreadPoolExecutor(max_workers=6) as pool: rows=list(pool.map(capture,unique.items()))
    # Python capture alone does not establish kernel acceptance. Probe actual
    # CLI conversion without executing deferred exports or writing user files.
    def probe(row):
        path,ok,reason=row
        if not ok: return row
        try:
            with tempfile.TemporaryDirectory(dir=out) as work:
                script=Path(work)/'input.py'; script.write_text(source(ROOT/path))
                cp=subprocess.run([str(ROOT/'target/release/neoblender'),'bpy',str(script),'--check-native'],cwd=work,capture_output=True,text=True,timeout=30)
                return (path,cp.returncode==0,'' if cp.returncode==0 else cp.stderr.strip())
        except Exception as e: return (path,False,type(e).__name__)
    with ThreadPoolExecutor(max_workers=3) as pool: native_rows=list(pool.map(probe,rows))
    report=dict(files=len(files),parsed=parsed,unique_parsable_scripts=len(unique),native_capture=sum(x[1] for x in rows),native_kernel=sum(x[1] for x in native_rows),common_calls=calls.most_common(100),fallback_reasons=collections.Counter(x[2] for x in rows if not x[1]).most_common(50),results=rows,kernel_results=native_rows)
    (out/'bpy_usage.json').write_text(json.dumps(report,indent=2))
    print('Corpus',parsed,'parseable',len(unique),'unique,',report['native_capture'],'capture passes,',report['native_kernel'],'native kernel passes',flush=True)


def mesh_metrics(path):
    g=read_glb(path); v=np.concatenate([x[1] for x in g['meshes']]); volume=0.; tris=0
    for _,p,f in g['meshes']:
        a,b,c=p[f[:,0]],p[f[:,1]],p[f[:,2]]
        volume+=abs(np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6)
        tris+=len(f)
    return dict(mesh_count=len(g['meshes']),tris=tris,aabb_min=v.min(axis=0).tolist(),aabb_max=v.max(axis=0).tolist(),volume_m3=float(volume))


def run(out, repeats):
    binary=ROOT/'target/release/neoblender'
    # Fixed, small corpus selection spanning primitive and material/camera workflows as well as bevel/array.
    near='bench/eval/results/replay_validation/responses/replay_near/'
    cases={t:ROOT/(near+t+'/bpy/s0.md') for t in ['sc05_snowman','ml02_glass_neon','hs02_rounded_block','ml01_product_shot','sc04_row_beside','sc02_shelf_align','hs01_plate_holes','hs03_hollow_cup']}
    cases['sc03_colonnade']=ROOT/'bench/eval/results/replay_validation/responses/replay_ref/sc03_colonnade/bpy/s0.md'
    for t in ['hs09_ladder_array','sc01_table']:
        cases[t]=ROOT/f'bench/eval/results/sub_v2/responses/claudecode_claude-sonnet-5-5/{t}/bpy/s2.md'
    env=dict(os.environ,NEOBLENDER_BLENDER_SOCKET=str(out/'blender.sock'))
    data=[]
    (out/'warm.py').write_text('import bpy\nbpy.ops.wm.read_factory_settings(use_empty=True)\nbpy.ops.mesh.primitive_cube_add()\n')
    try:
        # Warm the *same resident daemon* used for the reference, exclude startup from medians.
        subprocess.run([str(binary),'bpy',str(out/'warm.py'),'--blender-only','--out',str(out/'warm.glb')],env=env,cwd=out,check=True,capture_output=True,timeout=120)
        for id,p in cases.items():
            case=out/id; case.mkdir(exist_ok=True); script=case/'input.py'; script.write_text(source(p)); rec=dict(id=id,path=str(p.relative_to(ROOT)),backends={})
            for label,opt in [('native','--native-only'),('blender','--blender-only')]:
                wd=case/label; wd.mkdir(exist_ok=True); ms=[]; result=None
                for _ in range(repeats):
                    start=time.perf_counter(); cp=subprocess.run([str(binary),'bpy',str(script),opt],env=env,cwd=wd,capture_output=True,text=True,timeout=120); ms.append((time.perf_counter()-start)*1000)
                    if cp.returncode!=0: break
                    result=mesh_metrics(wd/'output.glb')
                rec['backends'][label]=dict(ok=cp.returncode==0,ms=ms,median_ms=statistics.median(ms),geometry=result,stdout=cp.stdout,stderr=cp.stderr)
            n=rec['backends']['native']; b=rec['backends']['blender']
            if n['ok'] and b['ok']:
                rec['speedup']=b['median_ms']/n['median_ms']; ng,bg=n['geometry'],b['geometry']; rec['aabb_max_error_m']=float(np.max(np.abs(np.asarray(ng['aabb_min']+ng['aabb_max'])-np.asarray(bg['aabb_min']+bg['aabb_max'])))); rec['volume_relative_error']=abs(ng['volume_m3']-bg['volume_m3'])/max(1e-9,bg['volume_m3'])
            data.append(rec); print(id,n['ok'],b['ok'],rec.get('speedup'),rec.get('aabb_max_error_m'),flush=True)
            (out/'bpy_bench.json').write_text(json.dumps(data,indent=2))
    finally:
        subprocess.run([str(binary),'blender','shutdown'],env=env,cwd=out,capture_output=True,timeout=30)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--repeats',type=int,default=5);p.add_argument('--inventory-only',action='store_true');a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);inventory(out)
    if not a.inventory_only: run(out,a.repeats)

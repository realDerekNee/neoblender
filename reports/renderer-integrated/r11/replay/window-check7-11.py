"""Separate unscored window diagnostics with frozen binaries in the same authorized FIFO lease."""
import sys,time,os
from pathlib import Path
sys.path[:0]=['bench/integrated','bench/core']
from locked import LOCK,locked,REPORT
z=REPORT/'integrated/r11/post-r7'
binary='target/release/deps/neoblender_render-9c81fd1e4ee86814'
if time.time()-LOCK.stat().st_mtime<497:
    with (z/'focus-corrected.log').open('x') as out:
        rc=locked(['target/release/deps/neoblender_render-7fac2cba8c5e7c73','metal_pt::core_metal_focus_guards','--ignored','--exact','--nocapture'],env=dict(os.environ,NB_RENDER_CORE='1'),stdout=out,stderr=-2).returncode
        if rc in (75,76):raise SystemExit(rc)
for name,params in [('strict',dict(NB_PHYSICS_REFERENCE='1')),('blend',dict(NB_SCENE_TRANSPORT='0,10,1,12,4,4,12,0,8')),('open',dict(NB_PHYSICS_UNCLAMPED='1'))]:
    if time.time()-LOCK.stat().st_mtime>465:break
    f=z/('window-'+name+'.log')
    if f.exists():continue
    with f.open('x') as out:
        proc=locked([binary,'tests::gpu_matches_cpu_in_a_window','--exact','--nocapture'],env=dict(os.environ,**params),stdout=out,stderr=-2)
    if proc.returncode in (75,76):break

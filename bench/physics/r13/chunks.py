"""Run under gpu_fifo.py with the Bistro executable and the executable after the follow-up."""
from pathlib import Path
import json
import os
import struct
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image

LOCK=Path(os.getenv("NB_BENCH_LOCK", "/Users/derek/Documents/.gpu-bench.lock"))


def check_lock():
    if int(LOCK.read_text())!=os.getppid():
        raise RuntimeError("Must run under the common CPU and GPU FIFO")


def sample(exe,gain,negative=False,stock=False):
    check_lock()
    scratch=Path(os.environ.get("U",Path.cwd()/".worktrees"))
    scratch.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        d=Path(tmp)
        Image.new("RGB",(8,8),(230,128,204)).save(d/"map0.png")
        with (d/"geometry.bin").open("wb") as f:
            for u,v in [(0,0),(1,0),(1,1),(0,0),(1,1),(0,1)]:
                f.write(struct.pack("<8f",2*u-1,2*v-1,0,0,0,1,u,v))
        surface=dict(base_color=[.11,.36,.86],metallic=0,roughness=.6,ior=1.45,
                     normal_tile=0,data_normal=True,use_bump_map_correction=True)
        spec=dict(width=96,height=96,exposure=0,film_exposure=gain,bounces=0,
            limits=dict(bounces=[2,2,2],clamp=[0,0],width=1,blur=0),
            camera=dict(id="cam",position=[0,0,2.5],target=[0,0,0],up=[0,1,0],lens_mm=50,
                        sensor_width_mm=36,dof_fstop=None,dof_focus_dist=2.5),
            shift=[0,0],lights=[dict(id="key",kind=dict(type="point",position=[3,0,1.5],radius=.01),
                             energy=100,color=[1,1,1])],
            profiles=[dict(axis=[1,0,0],reach=0,smooth=False,mis=False,cast_shadow=True)],
            environment=dict(bg_color=[0,0,0],strength=0),materials={"surface":surface},blocks=[["surface",2]])
        (d/"scene.json").write_text(json.dumps(spec))
        job=dict(out=tmp,name="film",height=96,ref=True,probe=False,runs=1,chunks=2,spp=8,
                 seed=42,tag="check",profile="scene",capture_linear=False)
        env={k:v for k,v in os.environ.items() if not k.startswith(("HB_","NB_"))}
        env.update(NB_RENDER_CORE="1",NB_ADAPTIVE="0",NB_CLAMP_INDIRECT="0",NB_FILTER_GLOSSY="0",
                   NB_BENCH_STOP_ON_RESET="1",NB_DUMP_AOV=str(d/"sample"))
        p=subprocess.run(["nice","-n","12",exe,json.dumps(job)],cwd=d,text=True,capture_output=True,env=env)
        if negative:
            assert "Metal retry" not in p.stderr and p.returncode!=0 and "duplicate linear sample chunk" in p.stderr,p.stderr[-400:]
            return p.returncode
        assert p.returncode==0 and "Metal retry" not in p.stderr,p.stderr[-400:]
        r,=[json.loads(l[7:]) for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        assert r["seeds"]==[42,43] and r["device"]=="metal" and (stock or r["film_exposure"]==gain)
        return np.array(Image.open(d/"check.png").convert("RGB"))

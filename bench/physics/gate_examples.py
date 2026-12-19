"""Synthetic counterexamples for published decision functions. No render timings."""
from ledger import show,save,refs
import ast,csv,json,math,tempfile
from pathlib import Path
def function(name,path,key):
    data=show(name,path)
    node=next(n for n in ast.parse(data).body if isinstance(n,ast.FunctionDef) and n.name==key)
    scope=dict(math=math,json=json,csv=csv)
    exec(compile(ast.Module(body=[node],type_ignores=[]),path,'exec'),scope)
    return scope[key]
rows=[]
gate=function("renderer-core","bench/core/product_score.py","gate")
target=dict(psnr=40,ssim=.99,edge_db=33,outliers=0)
c=gate(dict(target,outliers=1000),target)
assert c
rows.append(dict(branch="renderer-core",case="identical three input scores, change outliers from 0 to 1000",result=str(c)))
verify=function("video-denoise","bench/video_denoise/verify.py","check")
with tempfile.TemporaryDirectory(dir='.audit') as t:
    path=Path(t)
    sample=dict(gpu=True,cpu_frames=0,single_frame_gpu_frames=0,frames=25,width=1920,height=1080,
            requested_spp=64,temporal_keys=25,temporal_interiors=0,static_reuse_frames=0,
            temporal_motion_frames=25,temporal_min_history_pixels=1,temporal_history_pixels=25,ms=1000)
    (path/'fast.json').write_text(json.dumps(dict(artifacts=[dict(details=sample)])))
    text='frame,delta_db,crop_delta_db,video_temporal_rmse,still_temporal_rmse\n'
    for i in range(25): text+=f'{i},0,-10,10,1\n'
    (path/'fast-parity.csv').write_text(text)
    result=verify('fast',25,2,path)
    assert result['passed']
    rows.append(dict(branch="video-denoise",case="25 rows, equal PSNR, crop -10 dB, tRMSE 10 vs 1, one history pixel per frame",result=str(result['passed'])))
choose=function("render-studio","bench/nvidia_vs_cycles.py","time_for")
a=choose(40,dict(A=[(10,39,8),(40,41,32)]))
assert abs(a[0]-20)<1e-7 and a[1] and a[3]=='8-32'
rows.append(dict(branch="render-studio",case="target 40 dB, 39 dB at 10ms and 41 dB at 40ms",result=str(a)))
save("synthetic-gates.csv",rows)

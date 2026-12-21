"""Native, persistent Cycles after one warmup. No subtraction of estimated PNG IO."""
from pathlib import Path
import sys
path=Path('bench/caustics/cycles.py').resolve()
src=path.read_text()
# Independent reference only. Same 8192 sample positions, shorter readout intervals.
def sub(old,new):
    global src
    assert src.count(old)==1,(old,src.count(old))
    src=src.replace(old,new)
if sys.argv[sys.argv.index('--')+3]!='raw':
    sub('c.sample_subset_length = 2048', '''c.sample_subset_length = 1024
    c.use_auto_tile = True
    c.tile_size = 256
    assert c.use_auto_tile and c.tile_size==256 and c.use_sample_subset and c.sample_subset_length==1024
    assert name=='water' and c.sample_offset==offset and not offset%1024 and 0<=offset<8192
    assert c.samples==8192 and c.seed==117 and not c.use_denoising and not c.use_adaptive_sampling''')
    sub('chunk_{offset:06}_2048.exr','chunk_{offset:06}_1024.exr')
    sub('offset=offset, spp=2048','offset=offset, spp=1024, tile=c.tile_size, count=c.sample_subset_length, cap=c.samples')
    sub('assert len(files) == (8 if name == "perfume_glass" else 4)',"assert name=='water' and len(files)==8")
    sub('seed_source="eq5" if n == 1024 else str(c.seed)','seed_source=str(c.seed)')

scope=dict(__name__='__main__',__file__=str(path))
if sys.argv[sys.argv.index('--')+3]!='raw':
    exec(compile(src,str(path),'exec'),scope)
else:
    # Use exactly the scene, device, transform and config that render the raw chunks.
    pre,rest=src.split('\nif stage.startswith("chunk"):',1)
    exec(compile(pre,str(path),'exec'),scope)
    globals().update(scope)
    assert name=='water' and parts=='8192' and not c.use_denoising and not c.use_adaptive_sampling
    assert c.seed==42 and c.device=='GPU' and options==['scene']
    c.samples=8192
    times=[]
    for _ in range(3):
        start=time.perf_counter()
        if bpy.ops.render.render()!={'FINISHED'}:raise RuntimeError('incomplete render')
        times.append((time.perf_counter()-start)*1000)
        assert receipt(s,p)==transport and c.samples==8192 and c.device=='GPU'
    result=bpy.data.images['Render Result']
    png=dest/'8192.png'
    result.save_render(str(png),scene=s)
    fmt=s.render.image_settings
    fmt.file_format='OPEN_EXR';fmt.color_depth='32'
    exr=dest/'last.exr'
    result.save_render(str(exr),scene=s)
    frame=bpy.data.images.load(str(exr),check_existing=False)
    arr=np.empty((h,w,4),np.float32)
    frame.pixels.foreach_get(arr.ravel())
    linear=arr[::-1,:,:3].copy()
    assert np.isfinite(linear).all() and linear.max()>0
    linear.tofile(dest/'water.f32')
    bpy.data.images.remove(frame)
    exr.unlink()
    output(spp=c.samples,denoiser='none',adaptive=False,ms=times,first_ms=times[0],
           warm_ms=max(times[1:]),png=str(png),version=bpy.app.build_hash.decode(),timing='direct-render')

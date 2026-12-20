"""Native, persistent Cycles after one warmup. No subtraction of estimated PNG IO."""
from pathlib import Path
import sys
path=Path('bench/caustics/cycles.py').resolve()
src=path.read_text()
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

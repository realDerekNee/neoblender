"""Transfer Combined to a linear Blender image for projects with post-processing disabled."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np

def transfer(source,width,height,spp,write_pixels):
    from film_planes import open_film,unpack
    start=time.perf_counter()
    with open_film(source,width,height) as film:
        loaded=time.perf_counter()
        rgba=unpack(film,width,height,spp,{0})[0]
    normalized=time.perf_counter()
    write_pixels(rgba)
    done=time.perf_counter()
    return dict(ms=(done-start)*1000,phases_ms={'read':1000*(loaded-start),'normalize':1000*(normalized-loaded),'blender':1000*(done-normalized)})

def main():
    import bpy
    sys.path.insert(0,str(Path.cwd()/'bench/integrated'))
    from release_policy import compositor_active
    start=time.perf_counter()
    job=json.loads(sys.argv[-1])
    sys.path.insert(0,str(Path.cwd()/'bench/huge'))
    assert bpy.ops.wm.open_mainfile(filepath=job['blend'],load_ui=False,use_scripts=False)=={'FINISHED'}
    if bpy.app.autoexec_fail:raise RuntimeError('file script required')
    sc=bpy.context.scene
    r=sc.render
    w,h=job['width'],job['height']
    if w!=round(h*r.resolution_x/r.resolution_y) or compositor_active(sc):
        raise ValueError('Combined is valid only at the source aspect ratio with compositor OFF')
    if r.use_sequencer and sc.sequence_editor and len(sc.sequence_editor.strips):
        raise ValueError('project includes an output sequence')
    r.resolution_x,r.resolution_y,r.resolution_percentage=w,h,100
    r.dither_intensity=0
    im=bpy.data.images.new('Integrated Combined',width=w,height=h,alpha=True,float_buffer=True)
    im.alpha_mode='PREMUL'
    def feed(pixels):
        im.pixels.foreach_set(pixels.ravel())
        im.update()
    rows=[]
    prep=(time.perf_counter()-start)*1000
    for i in range(job['count']):
        item=transfer(Path(job['source'])/f'{i}.film',w,h,job['spp'],feed)
        dest=Path(job['out'])/str(i)
        r.image_settings.file_format='PNG'
        r.image_settings.color_mode='RGB'
        r.image_settings.color_depth='8'
        im.save_render(str(dest.with_suffix('.png')),scene=sc)
        pixels=np.empty((h,w,4),np.float32)
        im.pixels.foreach_get(pixels.ravel())
        rgb=pixels[::-1,:,:3].copy()
        if not np.isfinite(rgb).all() or rgb.max()<=0 or compositor_active(sc):
            raise ValueError('invalid Combined')
        rgb.tofile(dest.with_suffix('.rgb'))
        rows.append(dict(**item,sha=hashlib.sha256(rgb).hexdigest()))
    device=[r.compositor_device,r.compositor_precision]
    print('RESULT',json.dumps(dict(rows=rows,compositor=False,configured=device,project_device=device,prep_ms=prep,
         passes=[0],view=sc.view_settings.view_transform,look=sc.view_settings.look,exposure=sc.view_settings.exposure,
         gamma=sc.view_settings.gamma,camera=sc.camera.name,frame=sc.frame_current,version=bpy.app.build_hash.decode())),flush=True)
if __name__=='__main__':main()

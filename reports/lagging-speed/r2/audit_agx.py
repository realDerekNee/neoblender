"""Read back the same archived scene-linear numbers under the original view only."""
from pathlib import Path
import bpy, sys, numpy as np
dest=Path(sys.argv[-1])
source=dest.parents[2].parent/'.lag'
scene=bpy.context.scene
assert scene.view_settings.view_transform=='AgX'
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_depth='8'
scene.render.dither_intensity=0
print('View',scene.view_settings.look,scene.view_settings.exposure,scene.view_settings.gamma)
for tag in ['ref','base-365','base-2027','base-7919','fine-365','fine-2027','fine-7919']:
    x=np.load(source/'perfume_glass.npy') if tag=='ref' else np.fromfile(next((source/'high/p'/tag).glob('*.f32')),dtype='<f4').reshape(720,1280,3)
    assert x.shape==(720,1280,3) and np.isfinite(x).all()
    # Just the reflection rectangle. No scene rendering, geometry or ray dispatch.
    y=x[525:720,495:785]
    buf=np.ones((195,290,4),np.float32)
    buf[:,:,:3]=y[::-1]
    frame=bpy.data.images.new('audit',290,195,alpha=True,float_buffer=True)
    frame.pixels.foreach_set(buf.ravel())
    frame.save_render(str(dest/(tag+'.png')),scene=scene)
    bpy.data.images.remove(frame)
print('AgX readback complete')

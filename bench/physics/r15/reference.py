"""Display the locked 8192-spp linear reference via the actual Blender film transform."""
from pathlib import Path
import sys,bpy,numpy as np,json
src,cr,folder=map(Path,sys.argv[-3:])
s=bpy.context.scene
s.render.dither_intensity=0
s.render.image_settings.file_format="PNG"
s.render.image_settings.color_depth="8"
s.render.image_settings.color_mode="RGB"
s.render.resolution_percentage=100
s.render.resolution_x,s.render.resolution_y=1280,720
for k,p in (("truth",src),("check",cr)):
    x=np.load(p,allow_pickle=False) if k=="truth" else np.fromfile(p,"<f4").reshape(720,1280,3)
    assert x.shape==(720,1280,3) and np.isfinite(x).all()
    a=np.ones((720,1280,4),np.float32)
    a[...,:3]=x[::-1]
    image=bpy.data.images.new("linear-locked",width=1280,height=720,alpha=False,float_buffer=True)
    image.colorspace_settings.name="Linear Rec.709"
    image.pixels.foreach_set(a.ravel())
    image.update()
    image.save_render(str(folder/(k+".png")),scene=s)
    bpy.data.images.remove(image)
(folder/"transform.json").write_text(json.dumps({k:getattr(s.view_settings,k) for k in ("view_transform","look","exposure","gamma")}))

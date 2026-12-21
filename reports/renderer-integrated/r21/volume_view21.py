"""Native AgX transform of the three saved, unaltered measurement buffers. No renderer."""
import bpy,sys,numpy as np,json,hashlib
from pathlib import Path
root=Path(sys.argv[-1])
sc=bpy.context.scene
r=sc.render
v=sc.view_settings
assert v.view_transform=='AgX' and v.exposure==0 and v.gamma==1
r.dither_intensity=0
r.image_settings.file_format='PNG'
r.image_settings.color_mode='RGB'
r.image_settings.color_depth='8'
img=bpy.data.images.new('Current measured RGB',width=1920,height=1080,alpha=True,float_buffer=True)
img.alpha_mode='PREMUL'
arr=np.ones((1080,1920,4),np.float32)
for k in ['reference','cycles','neo']:
    a=np.load(root/(k+'.npy'),allow_pickle=False)
    assert a.shape==(1080,1920,3) and np.isfinite(a).all()
    arr[:,:,:3]=a[::-1]
    img.pixels.foreach_set(arr.ravel());img.update()
    dest=root/(k+'.png')
    img.save_render(str(dest),scene=sc)
    print('AGX21',json.dumps(dict(key=k,view=v.view_transform,look=v.look,exposure=v.exposure,gamma=v.gamma,input=hashlib.sha256(a.tobytes()).hexdigest(),png=hashlib.sha256(dest.read_bytes()).hexdigest())),flush=True)

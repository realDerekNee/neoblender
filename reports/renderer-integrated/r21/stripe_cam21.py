"""Reference-only, native pixel strips. Preserve scene and layer sample budgets. No measured frames."""
import os,sys,hashlib,json,struct
from pathlib import Path
import numpy as np
import bpy
script=Path('.integrate/rr21/src/bench/huge/project.py').resolve()
source=script.read_text()
assert __debug__ and hashlib.sha256(source.encode()).hexdigest()==os.environ['R21_CAMERA_HASH'] and bpy.app.build_hash==b'02f0899d78e3'
job=json.loads(sys.argv[-1])
lo,hi=job['rows21']
assert 0<=lo<hi<=1080 and job['backend']=='cycles' and job['profile']=='scene'
assert job['sweep'] in ('4:233:1','256:233:1','256:9941:1')
def strip(sc,r,c):
    assert not c.use_denoising and not c.use_adaptive_sampling and c.device=='GPU'
    assert not r.use_border and not c.use_sample_subset
    if hasattr(c,'use_auto_tile'):c.use_auto_tile=True
    c.tile_size=128
    r.use_border=True
    r.use_crop_to_border=True
    r.border_min_x=0.;r.border_max_x=1.
    r.border_min_y=(lo+.125)/1080 if lo else 0.
    r.border_max_y=(hi+.125)/1080 if hi<1080 else 1.
    print('BORDER',json.dumps([lo,hi,r.border_min_y,r.border_max_y,c.tile_size,c.samples,c.seed]),flush=True)
    # Raw inputs, including AO and Mist, are combined before the original compositor.
    r.use_compositing=False
def extract(dest,w,r,c):
    assert c.tile_size==128 and r.use_border and r.use_crop_to_border
    r.image_settings.media_type='MULTI_LAYER_IMAGE'
    r.image_settings.use_exr_interleave=True
    r.image_settings.file_format='OPEN_EXR_MULTILAYER'
    r.image_settings.color_mode='RGBA'
    r.image_settings.color_depth='32'
    r.image_settings.exr_codec='NONE'
    path=dest/'slice.exr'
    bpy.data.images['Render Result'].save_render(str(path),scene=bpy.context.scene)
    import io
    def readstr(f):
        s=bytearray()
        while True:
            x=f.read(1)
            assert x
            if x==b'\0':return s.decode()
            s.extend(x)
    with path.open('rb') as f:
        magic,vers=struct.unpack('<II',f.read(8))
        print('EXR',magic,vers,flush=True)
        assert magic==20000630 and vers&0x1a00==0
        data={}
        while True:
            k=readstr(f)
            if not k:break
            kind=readstr(f)
            n=struct.unpack('<i',f.read(4))[0]
            data[k]=f.read(n)
        assert data['compression']==b'\0'
        x0,y0,x1,y1=struct.unpack('<iiii',data['dataWindow'])
        stream=io.BytesIO(data['channels'])
        channels=[]
        while True:
            k=readstr(stream)
            if not k:break
            tag,_,sx,sy=struct.unpack('<i4sii',stream.read(16))
            assert tag==2 and sx==sy==1
            channels.append(k)
        print('CHANNELS',x0,y0,x1,y1,channels,flush=True)
        assert x1-x0+1==w and y1-y0+1==hi-lo
        offsets=np.frombuffer(f.read((hi-lo)*8),'<u8')
        planes=np.empty((hi-lo,len(channels),w),dtype='<f4')
        visited=set()
        for off in offsets:
            f.seek(int(off))
            y,count=struct.unpack('<ii',f.read(8))
            assert y0<=y<=y1 and y not in visited and count==w*4*len(channels)
            visited.add(y)
            planes[y-y0]=np.frombuffer(f.read(count),'<f4').reshape(len(channels),w)
    path.unlink()
    pixels={}
    for name in channels:
        if any('.'+q+'.' in name for q in ['Combined','AO','Mist','Ambient Occlusion']):
            pixels[name]=np.ascontiguousarray(planes[:,channels.index(name),:])
    assert pixels and all(np.isfinite(x).all() for x in pixels.values())
    np.savez(dest/'channels.npz',**pixels)
    print('SLICE',json.dumps(dict(lo=lo,hi=hi,width=w,channels=list(pixels),spp=c.samples,seed=c.seed)),flush=True)
at='            if bpy.ops.render.render() != {"FINISHED"}:'
assert source.count(at)==1
source=source.replace(at,'            strip(sc,r,c)\n'+at)
at='            actual = transport()'
source=source.replace(at,"            extract(dest,w,r,c)\n            r.use_compositing = original_compositing\n            r.use_border=False\n            r.use_crop_to_border=False\n"+at)
source=source.replace("            strip(sc,r,c)","            original_compositing=r.use_compositing\n            strip(sc,r,c)")
a=source.index('        stem = dest / (("" if take is None')
b=source.index('        rows.append(',a)
source=source[:a]+'        scene_rgb=(dest/"channels.npz").read_bytes()\n'+source[b:]
scope=dict(__name__='__main__',__file__=str(script),strip=strip,extract=extract)
exec(compile(source,str(script),'exec'),scope)

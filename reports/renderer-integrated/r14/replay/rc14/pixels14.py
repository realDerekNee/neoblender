"""Combine a fixed set of independently rendered EXRs. Never invoke a renderer here."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

def reduce_segments(segments):
    total=None
    seen=set()
    meta=[]
    for offset,rgba in segments:
        if rgba.dtype!=np.float32 or rgba.ndim!=3 or rgba.shape[-1]!=4 or not np.isfinite(rgba).all():
            raise ValueError('invalid RGBA')
        rgb=np.ascontiguousarray(rgba[::-1,:,:3])
        sha=hashlib.sha256(rgb).hexdigest()
        if sha in seen:raise ValueError('duplicate decoded RGB')
        seen.add(sha)
        meta.append(dict(offset=offset,mean32=float(rgba[:,:,:3].mean()),mean64=float(rgb.mean(dtype=np.float64)),pixels=sha))
        if total is None:total=np.zeros_like(rgba,dtype=np.float64)
        if rgba.shape!=total.shape:raise ValueError('resolution mismatch')
        total+=rgba
    if len(meta)!=16 or len(set(x['offset'] for x in meta))!=16:
        raise ValueError('missing or overlapping chunks')
    for key in ('mean32','mean64'):
        median=float(np.median([x[key] for x in meta]))
        if any(abs(x[key]-median)>.002*abs(median)+1e-4 for x in meta):
            raise ValueError('inconsistent chunk')
    return (total/16).astype('<f4'),meta

def main():
    import bpy
    args=json.loads(sys.argv[sys.argv.index('--')+1])
    root=Path(args['work'])
    src=Path(args['source_script'])
    assert hashlib.sha256(src.read_bytes()).hexdigest()==args['original_hash']
    sys.path.insert(0,str(src.parent/'integrated'))
    from product_controls import configure
    scene=bpy.context.scene
    prefs=bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type='METAL'
    prefs.get_devices()
    for dev in prefs.devices:dev.use=(dev.type=='METAL')
    scene.render.engine='CYCLES'
    scene.cycles.device='GPU'
    scene.render.resolution_x=args['w']
    scene.render.resolution_y=args['h']
    scene.render.resolution_percentage=100
    scene.cycles.use_denoising=False
    scene.cycles.use_adaptive_sampling=False
    transport=configure(scene,prefs)
    assert args['chunk']==512 and args['spp']==8192 and args['device']=='METAL'
    def load():
        for offset in args['accepted']:
            assert offset>=0 and offset%512==0
            item=root/f'chunk_{offset:06d}_512.exr'
            assert hashlib.sha256(item.read_bytes()).hexdigest()==args['sha'][item.name]
            img=bpy.data.images.load(str(item),check_existing=False)
            assert tuple(img.size)==(args['w'],args['h']) and img.is_float
            px=np.empty(len(img.pixels),np.float32)
            img.pixels.foreach_get(px)
            bpy.data.images.remove(img)
            yield offset,px.reshape(args['h'],args['w'],4)
    acc,info=reduce_segments(load())
    pixels=np.ascontiguousarray(acc[::-1,:,:3])
    assert [x['pixels'] for x in info]==args['expected_pixels']
    assert hashlib.sha256(pixels).hexdigest()==args['expected_mean']
    output=Path(args['out'])
    assert not output.exists() and not output.with_suffix('.npy').exists()
    np.save(output.with_suffix('.npy'),pixels)
    out=bpy.data.images.new('nb_ref_avg',args['w'],args['h'],alpha=True,float_buffer=True)
    out.pixels.foreach_set(acc.ravel())
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_depth='8'
    scene.render.image_settings.compression=0
    out.save_render(str(output),scene=scene)
    row=dict(device='METAL',blender=bpy.app.version_string,mode='still',w=args['w'],h=args['h'],
             spp=args['spp'],chunks=16,denoiser='NONE',adaptive=False,png=str(output),untimed_reference=True,
             transport=transport,chunk_means=[x['mean64'] for x in info],mean=float(pixels.mean(dtype=np.float64)),decoded=info)
    print('CYCLESJSON '+json.dumps(row,allow_nan=False),flush=True)

if __name__=='__main__':main()

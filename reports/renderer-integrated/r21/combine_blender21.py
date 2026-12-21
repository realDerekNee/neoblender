"""Combine untimed camera bands, then evaluate the source compositor just once per seed."""
import sys,os,json,hashlib
from pathlib import Path
import bpy, numpy as np
data=json.loads(sys.argv[-1])
d=Path(data['dest'])
ctrl=data['ctl']
w,h=ctrl['res']
def digest(a):return hashlib.sha256(a).hexdigest()
assert bpy.app.build_hash.decode()==data['version']
sc=bpy.context.scene
v=sc.view_settings
assert [sc.name,sc.camera.name,sc.frame_current,v.view_transform,v.look,v.exposure,v.gamma]==[ctrl[k] for k in ('scene','camera','frame','view','look','exposure','gamma')]
assert [[ly.name,ly.use,ly.samples] for ly in sc.view_layers]==ctrl['layers']
r=sc.render
r.resolution_x,r.resolution_y,r.resolution_percentage=w,h,100
r.dither_intensity=0
r.threads_mode='FIXED';r.threads=6
r.image_settings.file_format='PNG'
r.image_settings.color_mode='RGB'
r.image_settings.color_depth='8'
sc.cycles.use_denoising=False
assert [r.compositor_device,r.compositor_precision]==data['configured']
assert not r.use_border and not bpy.app.autoexec_fail
def frame(slices):
    coverage=np.zeros(h,np.int32)
    planes={}
    names=None
    for path,sha,lo,hi in slices:
        path=Path(path)
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
        with np.load(path,allow_pickle=False) as part:
            if names is None:names=set(part.files)
            assert set(part.files)==names
            for name in names:
                a=part[name]
                assert a.shape==(hi-lo,w) and a.dtype==np.float32 and np.isfinite(a).all()
                if name not in planes:planes[name]=np.zeros((h,w),dtype=np.float32)
                planes[name][lo:hi]=a[::-1]
            coverage[lo:hi]+=1
    assert np.all(coverage==1)
    return planes

def make_images():
    tree=sc.compositing_node_group
    assert tree and r.use_compositing
    assert not any(n.type=='OUTPUT_FILE' for n in tree.nodes)
    im={}
    for link in list(tree.links):
        node=link.from_node
        if node.type!='R_LAYERS':continue
        layer,slot=node.layer,link.from_socket.name
        assert not node.scene or node.scene==sc
        assert slot in ('Image','Ambient Occlusion','Mist')
        if (layer,slot) not in im:
            new=tree.nodes.new('CompositorNodeImage')
            new.image=bpy.data.images.new('Source '+slot,width=w,height=h,alpha=True,float_buffer=True)
            new.image.alpha_mode='PREMUL'
            im[layer,slot]=new
        tree.links.new(im[layer,slot].outputs['Image'],link.to_socket)
    for node in list(tree.nodes):
        if node.type=='R_LAYERS':
            assert not any(t.is_linked for t in node.outputs)
            tree.nodes.remove(node)
    class Film(bpy.types.RenderEngine):
        bl_idname='NB_REFERENCE_INPUT'
        bl_label='Linear source layers'
        bl_use_postprocess=True
        def render(self,dg):self.end_result(self.begin_result(0,0,w,h))
    bpy.utils.register_class(Film)
    r.engine=Film.bl_idname
    return im
images=make_images() if ctrl['compositor'] else {}
if not images:
    name,=[q[0] for q in ctrl['layers'] if q[1]]
    carrier=bpy.data.images.new('Linear film',width=w,height=h,alpha=True,float_buffer=True)
    carrier.alpha_mode='PREMUL'
for task in data['jobs']:
    planes=frame(task['slices'])
    def feed(image,layer,kind):
        prefix=layer+'.'+('Combined' if kind=='Image' else kind)+'.'
        ar=np.ones((h,w,4),np.float32)
        for j,ch in enumerate('RGBA' if kind=='Image' else 'RGB'):
            ar[:,:,j]=planes[prefix+('Z' if kind=='Mist' else ch)]
        image.pixels.foreach_set(ar.ravel());image.update()
        return ar
    name_out=d/(str(task['spp'])+'-'+str(task['seed']))
    if images:
        for (layer,kind),node in images.items():
            feed(node.image,layer,kind)
            node.image.update_tag()
        sc.update_tag()
        bpy.context.view_layer.update()
        assert bpy.ops.render.render()=={'FINISHED'}
        image=bpy.data.images['Render Result']
    else:
        ar=feed(carrier,name,'Image')
        image=carrier
    r.image_settings.file_format='PNG'
    r.image_settings.color_depth='8'
    image.save_render(str(name_out.with_suffix('.png')),scene=sc)
    if images:
        r.image_settings.file_format='OPEN_EXR'
        r.image_settings.color_depth='32'
        r.image_settings.exr_codec='NONE'
        exr=name_out.with_suffix('.exr')
        image.save_render(str(exr),scene=sc)
        result=bpy.data.images.load(str(exr),check_existing=False)
        ar=np.empty((h,w,4),np.float32)
        result.pixels.foreach_get(ar.ravel())
        bpy.data.images.remove(result);exr.unlink()
    rgb=ar[::-1,:,:3].copy()
    assert np.isfinite(rgb).all() and rgb.max()>0
    rgb.tofile(name_out.with_suffix('.rgb'))
    print('STITCH',json.dumps(dict(seed=task['seed'],spp=task['spp'],size=[w,h],channels=sorted(planes),rgb_sha256=digest(rgb),layers=list(images),parts=len(task['slices']))),flush=True)

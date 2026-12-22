"""Create two small image textures and an original calibration scene. No rendering."""
import bpy
from pathlib import Path
import json, math, sys, struct, zlib
import numpy as np

root=Path(sys.argv[-1]).resolve()
def image(name, pixels, space):
    def u32(n):return struct.pack(">I",n)
    def chunk(tag, payload):
        return u32(len(payload))+tag+payload+u32(zlib.crc32(tag+payload))
    h,w,_=pixels.shape
    data=b"".join(b"\0"+p.tobytes() for p in pixels)
    png=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",u32(w)+u32(h)+bytes([8,2,0,0,0]))+chunk(b"IDAT",zlib.compress(data))+chunk(b"IEND",b"")
    path=root/(name+".png")
    path.write_bytes(png)
    im=bpy.data.images.load(str(path))
    im.colorspace_settings.name=space
    im.pack()
    return im

bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
sc.render.engine="CYCLES"
sc.render.resolution_x=640
sc.render.resolution_y=384
sc.render.resolution_percentage=100
sc.cycles.use_light_tree=False
sc.cycles.max_bounces=2
sc.cycles.diffuse_bounces=1
sc.cycles.glossy_bounces=1
sc.cycles.transmission_bounces=1
sc.cycles.volume_bounces=0
sc.cycles.samples=8
sc.cycles.use_adaptive_sampling=False
sc.cycles.use_denoising=False
world=bpy.data.worlds.new("Slate")
sc.world=world
world.use_nodes=True
world.node_tree.nodes.get("Background").inputs["Color"].default_value=(.055,.061,.081,1)
bpy.ops.object.camera_add(location=(0,0,7.5))
sc.camera=bpy.context.object
sc.camera.data.lens=54
sc.camera.data.sensor_width=36
bpy.ops.object.light_add(type="POINT",location=(-1.22,3.6,4.2))
key=bpy.context.object.data
key.energy=605
key.shadow_soft_size=0

y,x=np.mgrid[:512,:512]
checker=(x//32+y//32)%2
albedo=np.array([[23,95,131],[245,180,51]],dtype="u1")[checker]
albedo[(x//128)%2==1]=np.array([[242,212,165],[171,76,57]],dtype="u1")[checker][(x//128)%2==1]
stripe=((x%64<3)|(y%64<3)) & (y<336)
albedo[stripe]=(249,249,242)
albedo[(y>150)&(y<315)&(x>35)&(x<477)]=(30,47,71)
for i,digit in enumerate(("111101101101101","111001111100111","111001001001001")):
    for k,d in enumerate(digit):
        if d=="1":
            c=110+i*108+(k%3)*27
            r=166+(k//3)*27
            albedo[r:r+26,c:c+26]=(253,222,143)
albedo[y>=352]=(176,176,176)
albedo[(y>=352)&(abs(x-256)<3)]=(30,47,71)
albedo[(y>=339)&(y<352)]=(39,54,70)
norm=np.zeros_like(albedo)
norm[:]=(128,128,255)
norm[(y>=352)&(x<256)]=(128,192,238)
norm[(y>=352)&(x>=256)]=(128,63,238)
norm[(x%32<=2)&(y<144)]=(166,128,249)
norm[(x%32>=29)&(y<144)]=(89,128,249)
color=image("chart",albedo,"sRGB")
normal=image("tilt",norm,"Non-Color")

def assign(product, generated):
    mat=bpy.data.materials.new("Tangent "+product)
    mat.use_nodes=True
    mat.displacement_method="BUMP"
    nt=mat.node_tree
    bs=nt.nodes.get('Principled BSDF')
    bs.inputs['Roughness'].default_value=0.75
    bs.inputs['Specular IOR Level'].default_value=0.0
    texcoord=nt.nodes.new('ShaderNodeTexCoord')
    channels=[]
    for im in [color, normal]:
        tex=nt.nodes.new('ShaderNodeTexImage')
        tex.image=im
        tex.extension="EXTEND"
        tex.interpolation="Linear"
        nt.links.new(texcoord.outputs["Generated" if generated else "UV"],tex.inputs['Vector'])
        channels.append(tex.outputs['Color'])
    nt.links.new(channels[0],bs.inputs['Base Color'])
    nm=nt.nodes.new('ShaderNodeNormalMap')
    nm.space='TANGENT'
    nt.links.new(channels[1],nm.inputs['Color'])
    nt.links.new(nm.outputs['Normal'],bs.inputs['Normal'])
    disp=nt.nodes.new("ShaderNodeDisplacement")
    disp.inputs['Scale'].default_value=0.002
    nt.links.new(channels[0],disp.inputs['Height'])
    nt.links.new(disp.outputs[0],nt.nodes.get("Material Output").inputs['Displacement'])
    obj=bpy.context.object
    obj.name=product
    obj.data.materials.append(mat)

bpy.ops.mesh.primitive_plane_add(size=2.20,location=(-1.22,0,0))
assign("plane",False)
# Give the no-UV sphere a stable face order across independent Blender launches.
# The two captures always share a single export, including its Mikk tangent stream.
radius, rings, segments = 1.085, 48, 80
vertices = [(0.0, 0.0, radius)]
for row in range(1, rings):
    theta = math.pi * row / rings
    for col in range(segments):
        phi = 2 * math.pi * col / segments
        vertices.append((radius*math.sin(theta)*math.cos(phi), radius*math.sin(theta)*math.sin(phi),
                         radius*math.cos(theta)))
south = len(vertices)
vertices.append((0.0, 0.0, -radius))
faces = []
for col in range(segments):
    i, j = col+1, (col+1)%segments+1
    faces.append((0, i, j))
    for row in range(1, rings-1):
        faces.extend(((i, i+segments, j), (j, i+segments, j+segments)))
        i += segments
        j += segments
    faces.append((i, south, j))
mesh = bpy.data.meshes.new("Sphere")
mesh.from_pydata(vertices, [], faces)
mesh.update()
ob = bpy.data.objects.new("Sphere", mesh)
sc.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob
ob.location = (1.18, 0, 0)
for f in ob.data.polygons:
    f.use_smooth = True
assign("no UV sphere",True)
print("FIXTURE",bpy.app.version_string,bpy.app.build_hash)
bpy.ops.wm.save_as_mainfile(filepath=str(root/"texture.blend"),compress=True)

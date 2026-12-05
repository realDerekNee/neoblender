"""Transactional bpy front end for trusted scene-building scripts.

This is deliberately a small, strict Blender API subset, not a Python sandbox.
A script either produces a complete description for the Rust kernel or requests
fallback; no native exports are written until the entire script has succeeded.
"""
from __future__ import annotations

import ast
import contextlib
import json
import math
import sys
import types


class Unsupported(Exception):
    pass


class Record:
    def __init__(self, **fields):
        self.__dict__.update(fields)

    def __setattr__(self, key, value):
        if key not in self.__dict__:
            raise Unsupported(f"{type(self).__name__}.{key}")
        old = self.__dict__[key]
        if isinstance(old, Vector):
            value = Vector(value)
        self.__dict__[key] = value

    def __getattr__(self, key):
        raise Unsupported(f"{type(self).__name__}.{key}")


class Vector(list):
    x = property(lambda s: s[0], lambda s, v: s.__setitem__(0, v))
    y = property(lambda s: s[1], lambda s, v: s.__setitem__(1, v))
    z = property(lambda s: s[2], lambda s, v: s.__setitem__(2, v))

    def __add__(self, other):
        return Vector(a+b for a,b in zip(self, other))

    def __sub__(self, other):
        return Vector(a-b for a,b in zip(self, other))

    def __mul__(self, k):
        return Vector(a*k for a in self)

    __rmul__ = __mul__

    def copy(self):
        return Vector(self)

    @property
    def length(self):
        return math.sqrt(sum(x*x for x in self))

    def normalized(self):
        return self * (1/self.length) if self.length else self.copy()

    def dot(self, other):
        return sum(a*b for a,b in zip(self,other))

    def __truediv__(self, value):
        return self * (1/value)

    def __neg__(self):
        return self * -1

    def cross(self, v):
        a,b,c=self; x,y,z=v
        return Vector((b*z-c*y,c*x-a*z,a*y-b*x))

    def to_track_quat(self, track, up):
        if (track,up) != ('-Z','Y'):
            raise Unsupported('only -Z/Y camera tracking is native')
        z = self.normalized() * -1
        x = Vector((0,0,1)).cross(z)
        if x.length < 1e-9:
            x=Vector((1,0,0))
        x=x.normalized(); y=z.cross(x)
        def euler():
            ry=math.asin(max(-1,min(1,-x[2])))
            if abs(math.cos(ry)) < 1e-8:
                return Vector((0,ry,math.atan2(-y[0],y[1])))
            return Vector((math.atan2(y[2],z[2]),ry,math.atan2(x[1],x[0])))
        return Record(to_euler=euler)


class Registry(list):
    def __init__(self, factory):
        super().__init__(); self.factory=factory

    def new(self, *args, **kwargs):
        if self.factory is None: raise Unsupported("custom node graph")
        obj=self.factory(*args, **kwargs)
        base=obj.name; suffix=1
        while self.get(obj.name) is not None:
            obj.name=f"{base}.{suffix:03d}"; suffix+=1
        self.append(obj); return obj

    def get(self, name, default=None):
        return next((x for x in self if x.name == name), default)

    def __getitem__(self, key):
        if isinstance(key,str):
            found=self.get(key)
            if found is None: raise Unsupported(f'unknown datablock: {key}')
            return found
        return super().__getitem__(key)

    def remove(self, item, do_unlink=False):
        super().remove(item)


class NodeTree(Record):
    def __init__(self, name, inputs):
        node=Record(name=name, type="BSDF_PRINCIPLED" if name=="Principled BSDF" else "BACKGROUND", inputs={k:Record(default_value=v) for k,v in inputs.items()})
        super().__init__(nodes=Registry(None))
        self.nodes.append(node)


class Material(Record):
    def __init__(self, name):
        super().__init__(name=name, users=0, use_nodes=True, diffuse_color=(.8,.8,.8,1), metallic=0., roughness=.5, node_tree=NodeTree('Principled BSDF', {
            'Base Color':(.8,.8,.8,1), 'Metallic':0., 'Roughness':.5, 'IOR':1.5,
            'Transmission Weight':0., 'Coat Weight':0., 'Coat Roughness':.03,
            'Emission Color':(0,0,0,1), 'Emission Strength':0., 'Alpha':1.,
        }))

    def dump(self):
        p=self.node_tree.nodes[0].inputs
        q={k:v.default_value for k,v in p.items()}
        return dict(name=self.name,base_color=q['Base Color'][:3] if self.use_nodes else self.diffuse_color[:3],
            metallic=q['Metallic'] if self.use_nodes else self.metallic,roughness=q['Roughness'] if self.use_nodes else self.roughness,ior=q['IOR'],transmission=q['Transmission Weight'],
            clearcoat=q['Coat Weight'],clearcoat_roughness=q['Coat Roughness'],emission=q['Emission Color'][:3],
            emission_strength=q['Emission Strength'],alpha=q['Alpha'])


class Mesh(Record):
    def __init__(self,name,primitive=None):
        super().__init__(name=name,users=0,kind='MESH',primitive=primitive,vertices=[],faces=[],materials=[],smooth=False,operations=[],polygon_flags=None)

    def from_pydata(self,vertices,edges,faces):
        if edges: raise Unsupported('loose edges in from_pydata')
        self.vertices=list(vertices); self.faces=list(faces); self.polygon_flags=None

    def update(self):
        pass

    def validate(self, verbose=False):
        if any(len(f)<3 or any(i<0 or i>=len(self.vertices) for i in f) for f in self.faces):
            raise Unsupported('invalid mesh')
        return False

    @property
    def polygons(self):
        # The native kernel uses a single smoothing angle, so arbitrary mixed face
        # shading still falls back. Do not expose fabricated primitive vertex indices.
        if self.polygon_flags is None:
            if self.primitive:
                kind,p=self.primitive
                count={'cube':lambda:6,'plane':lambda:1,'cylinder':lambda:int(p[2])+2,
                       'cone':lambda:int(p[3])+int(p[0]>0)+int(p[1]>0),
                       'sphere':lambda:int(p[1])*int(p[2]),'torus':lambda:int(p[2])*int(p[3])}[kind]()
                self.polygon_flags=[Record(use_smooth=self.smooth) for _ in range(count)]
            else:
                self.polygon_flags=[Record(use_smooth=self.smooth,vertices=tuple(f)) for f in self.faces]
        return self.polygon_flags

    def smoothing(self):
        flags={p.use_smooth for p in self.polygon_flags} if self.polygon_flags is not None else {self.smooth}
        if len(flags)>1: raise Unsupported('mixed polygon shading')
        return next(iter(flags),False)


class Modifier(Record):
    def __init__(self,name,type):
        if type == 'BEVEL': fields=dict(width=.1,segments=1,limit_method='ANGLE',angle_limit=math.radians(30),affect='EDGES',profile=.5,offset_type='OFFSET')
        elif type == 'ARRAY': fields=dict(count=2,use_relative_offset=True,relative_offset_displace=Vector((1,0,0)),use_constant_offset=False,constant_offset_displace=Vector((0,0,0)))
        elif type == 'DECIMATE': fields=dict(ratio=1.,decimate_type='COLLAPSE')
        elif type == 'SOLIDIFY': fields=dict(thickness=.01,offset=-1.,use_even_offset=False,use_rim=True)
        elif type == 'BOOLEAN': fields=dict(operation='DIFFERENCE',object=None,solver='EXACT',operand_type='OBJECT',use_self=False,use_hole_tolerant=False)
        else: raise Unsupported(f'modifier {type}')
        super().__init__(name=name,type=type,**fields)

    def dump(self):
        d=self.__dict__.copy()
        if self.type=='BEVEL' and (self.limit_method not in ('ANGLE','NONE') or self.affect!='EDGES' or self.profile!=.5 or self.offset_type!='OFFSET'): raise Unsupported('bevel selection')
        if self.type=='SOLIDIFY' and (self.offset!=-1 or not self.use_rim): raise Unsupported('solidify offset/rim')
        if self.type=='DECIMATE' and self.decimate_type!='COLLAPSE': raise Unsupported('decimate type')
        return d


class Object(Record):
    def __init__(self,name,object_data=None):
        if object_data is None: raise Unsupported('empty objects')
        super().__init__(name=name,data=object_data,type=object_data.kind,location=Vector((0,0,0)),rotation_euler=Vector((0,0,0)),
            scale=Vector((1,1,1)),modifiers=Registry(Modifier),hide_render=False,selected=False,linked=False, tracks={},parent=None)

    def select_set(self,state): self.selected=state
    def keyframe_insert(self,data_path,frame,index=-1):
        if data_path not in ('location','rotation_euler','scale') or index not in (-1,0,1,2) or self.type!='MESH': raise Unsupported('keyframe channel')
        points=self.tracks.setdefault(data_path, {})
        # A single scalar curve is equivalent to a vector curve only if the
        # unkeyed components remain constant. Validate at serialization below.
        if points and next(iter(points.values())).index != index: raise Unsupported('mixed keyframe component indices')
        points[float(frame)]=Record(value=list(getattr(self,data_path)),interpolation='BEZIER',index=index)
        return True

    @property
    def animation_data(self):
        slot=Record()
        return Record(action=Record(fcurves=[Record(data_path=k,keyframe_points=list(v.values())) for k,v in self.tracks.items()],slot=slot),action_slot=slot)


class BMVertices(list):
    def new(self, co):
        v=Record(co=Vector(co),index=len(self)); self.append(v); return v
    def ensure_lookup_table(self):
        pass
    def index_update(self):
        for i,v in enumerate(self): v.index=i


class BMFaces(list):
    def new(self, verts):
        f=Record(verts=list(verts),smooth=False,index=len(self)); self.append(f); return f
    def ensure_lookup_table(self):
        pass


class BMesh:
    def __init__(self): self.verts=BMVertices(); self.faces=BMFaces()
    def to_mesh(self,m):
        self.verts.index_update(); m.from_pydata([v.co for v in self.verts],[],[[v.index for v in f.verts] for f in self.faces]);
        flags={f.smooth for f in self.faces}
        if len(flags)>1: raise Unsupported('mixed BMesh face shading')
        m.smooth=next(iter(flags),False)
    def free(self): pass
    def normal_update(self): pass


def recalc_face_normals(bm,faces):
    if len(faces)!=len(bm.faces): raise Unsupported('partial BMesh normal recalculation')
    bm.verts.index_update()
    edges={}
    for i,f in enumerate(bm.faces):
        v=[p.index for p in f.verts]
        for a,b in zip(v,v[1:]+v[:1]): edges.setdefault(tuple(sorted((a,b))),[]).append((i,a<b))
    graph=[[] for _ in bm.faces]
    if any(len(f)>2 for f in edges.values()): raise Unsupported('nonmanifold BMesh normal recalculation')
    for fs in edges.values():
        if len(fs)==2:
            (a,ad),(b,bd)=fs; graph[a].append((b,ad==bd)); graph[b].append((a,ad==bd))
    flips={}
    for root in range(len(bm.faces)):
        if root in flips: continue
        flips[root]=False; stack=[root]; component=[]
        while stack:
            a=stack.pop(); component.append(a)
            for b,opposite in graph[a]:
                flag=flips[a]^opposite
                if b in flips and flips[b]!=flag: raise Unsupported('nonorientable BMesh')
                if b not in flips: flips[b]=flag; stack.append(b)
        volume=0.
        for a in component:
            vs=bm.faces[a].verts
            if flips[a]: vs.reverse()
            p=vs[0].co
            for j in range(1,len(vs)-1): volume+=sum(a*b for a,b in zip(p,vs[j].co.cross(vs[j+1].co)))
        if volume<0:
            for a in component: bm.faces[a].verts.reverse()
    return {}


def bmesh_translate(bm,verts,vec):
    for v in verts: v.co=v.co+vec
    return {}


def bmesh_scale(bm,verts,vec):
    for v in verts: v.co=Vector(a*b for a,b in zip(v.co,vec))
    return {}


def bmesh_cube(bm,size=2):
    h=size/2; verts=[bm.verts.new((x*h,y*h,z*h)) for x,y,z in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
    for face in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]: bm.faces.new([verts[i] for i in face])
    return {'verts':verts}


class World(Record):
    def __init__(self):
        super().__init__(use_nodes=True,color=(.05,.05,.05),node_tree=NodeTree('Background',{'Color':(.05,.05,.05,1),'Strength':1.}))


def capture(src):
    # Fallback before executing scripts importing modules beyond the native subset. Scripts are trusted
    # input, not a security boundary; exporting is deferred so failed attempts cannot leave half-built files.
    tree=ast.parse(src)
    modules=('bpy','math','mathutils','bmesh','bpy_extras','bpy_extras.anim_utils')
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(x.name not in modules for x in n.names): raise Unsupported('external import')
        if isinstance(n, ast.ImportFrom) and n.module not in modules: raise Unsupported(f'import {n.module}')
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('open','exec','eval','__import__','compile','input'): raise Unsupported('external side effects')
    data=Record(objects=Registry(Object),materials=Registry(Material),meshes=Registry(Mesh),
        cameras=Registry(lambda name:Record(name=name,users=0,kind='CAMERA',lens=50.,sensor_width=36.,type='PERSP',clip_start=.1,clip_end=1000.)),
        lights=Registry(lambda name,type:Record(name=name,users=0,kind='LIGHT',type=type,energy=10.,color=(1,1,1),shape='DISK',size=.25,size_y=.25,shadow_soft_size=.1,spot_size=math.pi/4,spot_blend=.15,angle=math.radians(.526))))
    def link(o):
        o.linked=True; o.data.users+=1
    collection=Record(objects=Record(link=link))
    render=Record(engine='CYCLES',resolution_x=1920,resolution_y=1080,resolution_percentage=100,fps=24,fps_base=1.,filepath='',film_transparent=False,image_settings=Record(file_format='PNG'))
    scene=Record(collection=collection,world=World(),camera=None,frame_start=1,frame_end=250,frame_current=1,render=render,cycles=Record(samples=32,use_denoising=True,device='CPU'),view_settings=Record(view_transform='AgX',look='None',exposure=0.,gamma=1.))
    active=Record(active=None)
    class Context(Record):
        @property
        def active_object(self): return active.active
        @property
        def object(self): return active.active
        @property
        def selected_objects(self): return [o for o in data.objects if o.selected]
    context=Context(scene=scene,collection=collection,view_layer=Record(objects=active,update=lambda:None))
    # Default Blender datablocks are represented by markers; unmodified factory objects require real Blender.
    for name in ('Cube','Camera','Light'):
        o=data.objects.new(name,Record(kind='FACTORY')); o.linked=True; o.selected=name=='Cube'
        if o.selected: active.active=o
    def reset(use_empty=False):
        if not use_empty: raise Unsupported('non-empty factory reset')
        for k in ('objects','meshes','materials','lights','cameras'): getattr(data,k).clear()
        active.active=None; scene.camera=None; scene.world=World()
    def select_all(action='SELECT'):
        if action not in ('SELECT','DESELECT'): raise Unsupported('selection action')
        for o in data.objects: o.selected=action=='SELECT'
    def delete(use_global=False,confirm=True):
        for o in list(data.objects):
            if o.selected: data.objects.remove(o)
        active.active=None
    def add(kind,params,location,rotation,scale):
        select_all('DESELECT'); m=data.meshes.new(kind.title(),primitive=[kind,params]); o=data.objects.new(kind.title(),m)
        link(o); o.selected=True; o.location=location; o.rotation_euler=rotation; o.scale=scale; active.active=o
        return {'FINISHED'}
    def cube(size=2.,location=(0,0,0),rotation=(0,0,0),scale=(1,1,1)):
        return add('cube',[size],location,rotation,scale)
    def cylinder(vertices=32,radius=1.,depth=2.,end_fill_type='NGON',location=(0,0,0),rotation=(0,0,0),scale=(1,1,1)):
        if end_fill_type!='NGON': raise Unsupported('cylinder cap')
        return add('cylinder',[radius,depth,vertices],location,rotation,scale)
    def cone(vertices=32,radius1=1.,radius2=0.,depth=2.,end_fill_type='NGON',location=(0,0,0),rotation=(0,0,0),scale=(1,1,1)):
        if end_fill_type!='NGON': raise Unsupported('cone cap')
        return add('cone',[radius1,radius2,depth,vertices],location,rotation,scale)
    def sphere(segments=32,ring_count=16,radius=1.,location=(0,0,0),rotation=(0,0,0),scale=(1,1,1)):
        return add('sphere',[radius,segments,ring_count],location,rotation,scale)
    def torus(major_segments=48,minor_segments=12,major_radius=1.,minor_radius=.25,location=(0,0,0),rotation=(0,0,0),scale=(1,1,1)):
        return add('torus',[major_radius,minor_radius,major_segments,minor_segments],location,rotation,scale)
    def plane(size=2.,location=(0,0,0),rotation=(0,0,0),scale=(1,1,1)):
        return add('plane',[size],location,rotation,scale)
    def special(kind,location=(0,0,0),rotation=(0,0,0),type='POINT'):
        select_all('DESELECT'); d=data.cameras.new('Camera') if kind=='CAMERA' else data.lights.new('Light',type)
        o=data.objects.new(d.name,d); o.location=location; o.rotation_euler=rotation; link(o); o.selected=True; active.active=o
        if kind=='CAMERA' and scene.camera is None: scene.camera=o
    def apply_transform(location=True,rotation=True,scale=True):
        for o in context.selected_objects:
            if o.type!='MESH': raise Unsupported('transform_apply non-mesh')
            if (location and not rotation and any(o.rotation_euler)) or (rotation and not scale and list(o.scale)!=[1,1,1]): raise Unsupported('partial noncommuting transform')
            o.data.operations.append(dict(type='TRANSFORM',location=o.location.copy() if location else [0]*3,rotation=o.rotation_euler.copy() if rotation else [0]*3,scale=o.scale.copy() if scale else [1]*3))
            if location: o.location=(0,0,0)
            if rotation: o.rotation_euler=(0,0,0)
            if scale: o.scale=(1,1,1)
    def apply_modifier(modifier):
        o=active.active
        if not o or o.type!='MESH': raise Unsupported('modifier active mesh')
        m=o.modifiers[modifier]
        if m is not o.modifiers[0]: raise Unsupported('out-of-order modifier application')
        o.data.operations.append(json.loads(json.dumps(dump_modifier(o,m,set())))); o.modifiers.remove(m)
    def dump_modifier(o,m,stack):
        if m.type!='BOOLEAN': return m.dump()
        if m.solver!='EXACT' or m.operand_type!='OBJECT' or m.use_self or m.use_hole_tolerant: raise Unsupported('boolean solver/options')
        tool=m.object
        if not isinstance(tool,Object) or tool.type!='MESH' or tool is o or tool.parent is not None or tool.tracks or o.tracks: raise Unsupported('animated, parented or invalid boolean operand')
        return dict(type='BOOLEAN',operation=m.operation,tool=geometry(tool,stack),
                    tool_transform=dict(location=tool.location.copy(),rotation=tool.rotation_euler.copy(),scale=tool.scale.copy()),
                    target_transform=dict(location=o.location.copy(),rotation=o.rotation_euler.copy(),scale=o.scale.copy()))
    def geometry(o,stack):
        if id(o) in stack: raise Unsupported('cyclic boolean modifier')
        stack=stack|{id(o)}; m=o.data
        # Material/animation are object-level, not part of a CSG operand.
        return dict(primitive=m.primitive,vertices=m.vertices,faces=m.faces,smooth=m.smoothing(),
                    operations=m.operations+[dump_modifier(o,v,stack) for v in o.modifiers])
    def shade_smooth():
        for o in context.selected_objects:
            if o.type=='MESH':
                o.data.smooth=True
                if o.data.polygon_flags is not None:
                    for p in o.data.polygon_flags: p.use_smooth=True
    exports=[]; snapshots=[]
    def defer(flag,path):
        if any(e[0]==flag for e in exports): raise Unsupported('multiple exports of the same kind')
        snapshots.append(json.dumps(describe(),sort_keys=True,allow_nan=False))
        exports.append([flag,path]); return {'FINISHED'}
    def export(filepath,export_format='GLB',**kwargs):
        if export_format!='GLB' or any(k not in ('export_apply','export_animations') or not v for k,v in kwargs.items()): raise Unsupported('glTF export options')
        return defer('--out',filepath)
    def save(filepath): return defer('--blend',filepath)
    def render_still(write_still=False,animation=False):
        if not write_still or animation or not render.filepath or render.image_settings.file_format!='PNG': raise Unsupported('render mode')
        p=render.filepath if render.filepath.lower().endswith('.png') else render.filepath+'.png'
        return defer('--pathtrace',p)
    bpy=types.ModuleType('bpy'); bpy.data=data; bpy.context=context
    bpy.ops=Record(mesh=Record(primitive_cube_add=cube,primitive_cylinder_add=cylinder,primitive_uv_sphere_add=sphere,primitive_cone_add=cone,primitive_torus_add=torus,primitive_plane_add=plane),
        object=Record(select_all=select_all,delete=delete,transform_apply=apply_transform,modifier_apply=apply_modifier,shade_smooth=shade_smooth,camera_add=lambda **kw:special('CAMERA',**kw),light_add=lambda **kw:special('LIGHT',**kw)),
        wm=Record(read_factory_settings=reset,save_as_mainfile=save),export_scene=Record(gltf=export),render=Record(render=render_still))
    sys.modules['bpy']=bpy; mu=types.ModuleType('mathutils'); mu.Vector=Vector; mu.Euler=Vector; sys.modules['mathutils']=mu
    # Blender 4.4+ action slots: the common single-object channel bag accessor.
    # Reject unknown slots rather than inventing a curve.
    extras=types.ModuleType('bpy_extras'); extras.__path__=[]; anim=types.ModuleType('bpy_extras.anim_utils')
    def channelbag(action,slot):
        if slot is not action.slot: raise Unsupported('action slot')
        return Record(fcurves=action.fcurves)
    anim.action_get_channelbag_for_slot=channelbag; extras.anim_utils=anim
    sys.modules['bpy_extras']=extras; sys.modules['bpy_extras.anim_utils']=anim
    bm=types.ModuleType('bmesh'); bm.new=BMesh; bm.ops=Record(recalc_face_normals=recalc_face_normals,translate=bmesh_translate,scale=bmesh_scale,create_cube=bmesh_cube); sys.modules['bmesh']=bm
    def describe():
        objects=[]
        for o in data.objects:
            if not o.linked: continue
            if o.type=='FACTORY': raise Unsupported('factory objects retained')
            if o.parent is not None: raise Unsupported('object parenting')
            obj=dict(name=o.name,kind=o.type,location=o.location,rotation=o.rotation_euler,scale=o.scale,visible=not o.hide_render)
            if o.type=='MESH':
                m=o.data
                if len(m.materials)>1: raise Unsupported('multiple mesh material slots')
                for channel,points in o.tracks.items():
                    index=next(iter(points.values())).index
                    if index!=-1 and any(any(v.value[i]!=getattr(o,channel)[i] for i in range(3) if i!=index) for v in points.values()): raise Unsupported('changing unkeyed components')
                obj.update(geometry(o,set()),material=m.materials[0].dump() if m.materials else Material('default').dump(),tracks={k:[dict(frame=f,**v.__dict__) for f,v in sorted(points.items())] for k,points in o.tracks.items()})
            else: obj['data']=o.data.__dict__; obj['active_camera']=o is scene.camera
            objects.append(obj)
        if len({o['name'] for o in objects})!=len(objects): raise Unsupported('duplicate object names')
        if render.film_transparent or scene.view_settings.gamma!=1 or scene.view_settings.look != 'None' or scene.view_settings.view_transform not in ('AgX','Standard') or render.engine!='CYCLES': raise Unsupported('unmapped render/color settings')
        w=scene.world; bg=w.node_tree.nodes[0].inputs
        return dict(objects=objects,world_color=list(bg['Color'].default_value[:3] if w.use_nodes else w.color),world_strength=bg['Strength'].default_value if w.use_nodes else 1.,
            timeline=dict(fps=render.fps/render.fps_base,start_frame=scene.frame_start,end_frame=scene.frame_end),
            settings=dict(width=render.resolution_x*render.resolution_percentage//100,height=render.resolution_y*render.resolution_percentage//100,samples=scene.cycles.samples,frame=scene.frame_current,look=scene.view_settings.view_transform,exposure=scene.view_settings.exposure,denoise=scene.cycles.use_denoising))
    with contextlib.redirect_stdout(sys.stderr): exec(compile(tree,'<bpy-compat>','exec'),{'__name__':'__main__'})
    result=describe()
    if any(s!=json.dumps(result,sort_keys=True,allow_nan=False) for s in snapshots): raise Unsupported('scene changed after deferred export')
    result['exports']=exports
    return result

def main():
    try:
        description=capture(sys.stdin.read())
        print(json.dumps({'ok':True,'description':description},allow_nan=False))
    except Exception as exc:
        print(json.dumps({'ok':False,'reason':f'{type(exc).__name__}: {exc}'}))


if __name__=='__main__': main()

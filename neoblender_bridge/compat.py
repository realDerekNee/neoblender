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
import os
import struct
import sys
import types


class Unsupported(Exception):
    # Every attempted unsupported operation is remembered, so a script that
    # wraps one in try/except cannot silently continue down a path that real
    # Blender would not take (Blender would have succeeded there).
    raised = []

    def __init__(self, *args):
        super().__init__(*args)
        Unsupported.raised.append(str(args[0]) if args else '')


class Record:
    def __init__(self, **fields):
        self.__dict__.update(fields)

    def user_clear(self):
        # ID.user_clear(): zero the user count; current users keep referencing it.
        if 'users' not in self.__dict__:raise Unsupported(f'{type(self).__name__}.user_clear')
        self.__dict__['users']=0

    def __setattr__(self, key, value):
        if key not in self.__dict__:
            raise Unsupported(f"{type(self).__name__}.{key}")
        old = self.__dict__[key]
        if isinstance(old, Vector):
            value = type(old)(value)
        self.__dict__[key] = value

    def __getattr__(self, key):
        raise Unsupported(f"{type(self).__name__}.{key}")


class Vector(list):
    x = property(lambda s: s[0], lambda s, v: s.__setitem__(0, v))
    y = property(lambda s: s[1], lambda s, v: s.__setitem__(1, v))
    z = property(lambda s: s[2], lambda s, v: s.__setitem__(2, v))
    w = property(lambda s: s[3], lambda s, v: s.__setitem__(3, v))

    def __add__(self, other):
        return Vector(a+b for a,b in zip(self, other))

    def __sub__(self, other):
        return Vector(a-b for a,b in zip(self, other))

    def __mul__(self, k):
        return Vector(a*k for a in self)

    __rmul__ = __mul__

    def __iadd__(self,other):self[:]=self+other; return self
    def __isub__(self,other):self[:]=self-other; return self
    def __imul__(self,k):self[:]=self*k; return self

    def copy(self):
        return Vector(self)

    @property
    def length(self):
        return math.sqrt(sum(x*x for x in self))

    def normalized(self):
        return self * (1/self.length) if self.length else self.copy()

    def normalize(self): self[:] = self.normalized()

    def angle(self, other):
        if not self.length or not Vector(other).length: raise Unsupported('angle of zero vector')
        return math.acos(max(-1,min(1,self.normalized().dot(Vector(other).normalized()))))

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
        if self.length<1e-12:raise Unsupported('zero tracking direction')
        z = self.normalized() * -1
        x = Vector((0,0,1)).cross(z)
        if x.length < 1e-9:
            x=Vector((1,0,0))
        x=x.normalized(); y=z.cross(x)
        return Quaternion.from_matrix(Matrix(zip(x,y,z)))

    def rotation_difference(self, other):
        a=self.normalized(); b=Vector(other).normalized()
        if not a.length or not b.length: raise Unsupported('rotation of zero vector')
        d=max(-1,min(1,a.dot(b)))
        if d<-1+1e-10:
            axis=a.cross((1,0,0))
            if axis.length<1e-10: axis=a.cross((0,1,0))
            return Quaternion(axis,math.pi)
        return Quaternion((1+d,*a.cross(b))).normalized()


class Matrix(list):
    """Small affine/linear mathutils subset; actual matrix multiplication, not placeholders."""
    def __init__(self, rows=None):
        super().__init__([Vector(r) for r in (rows if rows is not None else Matrix.Identity(4))])
        if len(self) not in (3,4) or any(len(r)!=len(self) for r in self): raise Unsupported('matrix dimensions')

    @staticmethod
    def Identity(n): return Matrix([[int(i==j) for j in range(n)] for i in range(n)])

    @staticmethod
    def Translation(v):
        m=Matrix.Identity(4)
        for i in range(3): m[i][3]=v[i]
        return m

    @staticmethod
    def Diagonal(v): return Matrix([[v[i] if i==j else 0 for j in range(len(v))] for i in range(len(v))])

    @staticmethod
    def Rotation(angle,size,axis):
        if isinstance(axis,str): axis={'X':(1,0,0),'Y':(0,1,0),'Z':(0,0,1)}[axis]
        m=Quaternion(axis,angle).to_matrix()
        if size==3: return m
        if size==4: return m.to_4x4()
        raise Unsupported('matrix rotation dimension')

    @staticmethod
    def Scale(factor,size,axis=None):
        if axis is None: return Matrix.Diagonal((factor,)*3+((1,) if size==4 else ()))
        v=Vector(axis).normalized()
        m=Matrix([[int(i==j)+(factor-1)*v[i]*v[j] for j in range(3)] for i in range(3)])
        return m if size==3 else m.to_4x4()

    def copy(self): return Matrix(self)

    def __matmul__(self,other):
        if isinstance(other,Matrix):
            if len(self)!=len(other): raise Unsupported('matrix multiply dimension mismatch')
            return Matrix([[sum(a*b for a,b in zip(r,c)) for c in zip(*other)] for r in self])
        v=Vector(other)
        if len(self)==4 and len(v)==3: return Vector(r.dot([*v,1]) for r in self[:3])
        if len(v)!=len(self): raise Unsupported('matrix vector dimension mismatch')
        return Vector(r.dot(v) for r in self)

    def to_3x3(self): return Matrix([r[:3] for r in self[:3]])

    def to_4x4(self):
        if len(self)==4:return self.copy()
        return Matrix([[*r,0] for r in self]+[[0,0,0,1]])

    def inverted(self):
        n=len(self); rows=[list(r)+[int(i==j) for j in range(n)] for i,r in enumerate(self)]
        for col in range(n):
            pivot=max(range(col,n),key=lambda i:abs(rows[i][col]))
            if abs(rows[pivot][col])<1e-14: raise Unsupported('singular matrix')
            rows[col],rows[pivot]=rows[pivot],rows[col]; p=rows[col][col]
            rows[col]=[v/p for v in rows[col]]
            for i in range(n):
                if i!=col:
                    k=rows[i][col]; rows[i]=[a-k*b for a,b in zip(rows[i],rows[col])]
        return Matrix([r[n:] for r in rows])

    def to_euler(self,order='XYZ',euler_compat=None):
        if order!='XYZ': raise Unsupported('Euler conversion order')
        m=self.to_3x3(); ry=math.asin(max(-1,min(1,-m[2][0])))
        if abs(math.cos(ry)) < 1e-8:
            if euler_compat is not None:raise Unsupported('Euler compatibility at gimbal pole')
            return Euler((math.atan2(-m[1][2],m[1][1]),ry,0))
        solution=(math.atan2(m[2][1],m[2][2]),ry,math.atan2(m[1][0],m[0][0]))
        if euler_compat is None:return Euler(solution)
        # Both XYZ branches represent the same rotation. Unwrap around the
        # previous sample, avoiding an artificial turn at the +/- pi seam.
        # Exact pose at each dense camera key; sparse in-between rotation may differ.
        def unwrap(v):return Euler(x+round((p-x)/(2*math.pi))*2*math.pi for x,p in zip(v,euler_compat))
        a=unwrap(solution);b=unwrap((solution[0]+math.pi,math.pi-solution[1],solution[2]+math.pi))
        return min((a,b),key=lambda v:sum(abs(x-y) for x,y in zip(v,euler_compat)))

    def to_quaternion(self): return Quaternion.from_matrix(self.to_3x3())


class Euler(Vector):
    def __init__(self, angles=(0,0,0), order='XYZ'):
        if order!='XYZ': raise Unsupported('non-XYZ Euler rotation')
        super().__init__(angles)
    def to_matrix(self):
        x,y,z=self
        return Matrix.Rotation(z,3,'Z') @ Matrix.Rotation(y,3,'Y') @ Matrix.Rotation(x,3,'X')
    def to_quaternion(self): return self.to_matrix().to_quaternion()
    def copy(self): return Euler(self)


class Quaternion(Vector):
    # Blender stores w,x,y,z (not glTF's x,y,z,w).
    w=property(lambda s:s[0],lambda s,v:s.__setitem__(0,v))
    x=property(lambda s:s[1],lambda s,v:s.__setitem__(1,v))
    y=property(lambda s:s[2],lambda s,v:s.__setitem__(2,v))
    z=property(lambda s:s[3],lambda s,v:s.__setitem__(3,v))
    def __init__(self,values=(1,0,0,0),angle=None):
        if angle is not None:
            v=Vector(values).normalized(); values=(math.cos(angle/2),*(v*math.sin(angle/2)))
        super().__init__(values)
        if len(self)!=4:raise Unsupported('invalid quaternion')
    def copy(self): return Quaternion(self)
    def normalized(self):
        if self.length<1e-14:raise Unsupported('zero quaternion')
        return Quaternion(v/self.length for v in self)
    def negate(self):self[:]=[-v for v in self]
    def make_compatible(self,other):
        # Same rotation, sign nearest `other` (unit quaternions only).
        other=Quaternion(other)
        if abs(self.length-1.)>1e-6 or abs(other.length-1.)>1e-6:raise Unsupported('make_compatible of non-unit quaternions')
        if self.dot(other)<0:self.negate()
    def __neg__(self):return Quaternion(-v for v in self)
    def to_matrix(self):
        w,x,y,z=self.normalized()
        return Matrix(((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)),(2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)),(2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y))))
    @staticmethod
    def from_matrix(m):
        tr=m[0][0]+m[1][1]+m[2][2]
        if tr>0:
            t=math.sqrt(max(0,1+tr))*2
            q=(t/4,(m[2][1]-m[1][2])/t,(m[0][2]-m[2][0])/t,(m[1][0]-m[0][1])/t)
        else:
            i=max(range(3),key=lambda i:m[i][i]); j=(i+1)%3; k=(i+2)%3
            t=2*math.sqrt(max(0,1+m[i][i]-m[j][j]-m[k][k])); a=[0,0,0]
            a[i]=t/4; a[j]=(m[i][j]+m[j][i])/t; a[k]=(m[i][k]+m[k][i])/t
            q=((m[k][j]-m[j][k])/t,*a)
        return Quaternion(q).normalized()
    def to_euler(self,order='XYZ',euler_compat=None):return self.to_matrix().to_euler(order,euler_compat)
    def __matmul__(self,v): return self.to_matrix() @ v


def matrix_trs(location,rotation,scale):
    return Matrix.Translation(location) @ Euler(rotation).to_matrix().to_4x4() @ Matrix.Diagonal((*scale,1))


def decompose_trs(m):
    if len(m)!=4 or any(abs(a-b)>1e-9 for a,b in zip(m[3],[0,0,0,1])):raise Unsupported('non-affine transform')
    columns=[Vector(m[j][i] for j in range(3)) for i in range(3)]
    scale=Vector(c.length for c in columns)
    if min(scale)<1e-12:raise Unsupported('singular transform')
    basis=[c/s for c,s in zip(columns,scale)]
    if any(abs(basis[i].dot(basis[j]))>1e-7 for i in range(3) for j in range(i)):raise Unsupported('sheared object transform')
    if basis[0].cross(basis[1]).dot(basis[2])<0:scale[2]*=-1; basis[2]*=-1
    return Vector(r[3] for r in m[:3]),Matrix(zip(*basis)).to_euler(),scale


class Registry(list):
    attempted_custom_nodes=False
    on_remove=None  # capture-installed datablock removal cascade
    def __init__(self, factory):
        super().__init__(); self.factory=factory

    def new(self, *args, **kwargs):
        if self.factory is None:
            Registry.attempted_custom_nodes=True
            raise Unsupported("custom node graph")
        return self._append_unique(self.factory(*args, **kwargs))

    def _append_unique(self,obj):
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
        if isinstance(item,Object):
            if item.type not in ('FACTORY','EMPTY'):item.data.users-=1
            if '_action' in item.__dict__:item.__dict__['_action'].users-=1
            for c in list(item.__dict__.get('_collections',())):c.objects._drop(item)
            item.linked=False
        elif Registry.on_remove is not None:Registry.on_remove(item)
        super().remove(item)


class Socket(Record):
    def __init__(self,node,name,identifier,default,is_output):
        fields=dict(name=name,identifier=identifier,node=node,is_output=is_output,enabled=True,hide=False)
        if default is not None:fields['default_value']=default
        super().__init__(**fields)
    @property
    def is_linked(self):
        tree=getattr(self.node,'__dict__',{}).get('_tree')
        return tree is not None and any(l.from_socket is self or l.to_socket is self for l in tree.links)
    @property
    def links(self):
        tree=getattr(self.node,'__dict__',{}).get('_tree')
        return [] if tree is None else [l for l in tree.links if l.from_socket is self or l.to_socket is self]


class Sockets(list):
    """bpy_prop_collection of node sockets: string keys match the identifier, then the name."""
    def _find(self,key):
        return next((s for s in self if s.identifier==key),None) or next((s for s in self if s.name==key),None)
    def __getitem__(self,key):
        if isinstance(key,str):
            found=self._find(key)
            if found is None:raise KeyError(f'bpy_prop_collection[key]: key "{key}" not found')
            return found
        return super().__getitem__(key)
    def get(self,key,default=None):
        found=self._find(key)
        return default if found is None else found
    def __contains__(self,key):
        return self._find(key) is not None if isinstance(key,str) else any(s is key for s in self)
    def keys(self):return [s.name for s in self]
    def values(self):return list(self)
    def items(self):return [(s.name,s) for s in self]


# Blender 5.3 socket lists (name, identifier, default) in RNA order, so names,
# identifiers and integer indices resolve like the real node.
PRINCIPLED_SOCKETS=[('Base Color','Base Color',(.8,.8,.8,1.)),('Metallic','Metallic',0.),('Roughness','Roughness',.5),('IOR','IOR',1.5),
    ('Alpha','Alpha',1.),('Thin Wall','Thin Wall',False),('Normal','Normal',(0.,0.,0.)),('Weight','Weight',0.),('Diffuse Roughness','Diffuse Roughness',0.),
    ('Subsurface Weight','Subsurface Weight',0.),('Subsurface Radius','Subsurface Radius',(1.,.2,.1)),('Subsurface Scale','Subsurface Scale',.005),
    ('Subsurface IOR','Subsurface IOR',1.4),('Subsurface Anisotropy','Subsurface Anisotropy',0.),('Specular IOR Level','Specular IOR Level',.5),
    ('Specular Tint','Specular Tint',(1.,1.,1.,1.)),('Anisotropic','Anisotropic',0.),('Anisotropic Rotation','Anisotropic Rotation',0.),
    ('Tangent','Tangent',(0.,0.,0.)),('Transmission Weight','Transmission Weight',0.),('Transmission Dispersion Scale','Transmission Dispersion Scale',0.),
    ('Transmission Dispersion Abbe Number','Transmission Dispersion Abbe Number',20.),('Coat Weight','Coat Weight',0.),('Coat Roughness','Coat Roughness',.03),
    ('Coat IOR','Coat IOR',1.5),('Coat Tint','Coat Tint',(1.,1.,1.,1.)),('Coat Normal','Coat Normal',(0.,0.,0.)),('Sheen Weight','Sheen Weight',0.),
    ('Sheen Roughness','Sheen Roughness',.5),('Sheen Tint','Sheen Tint',(1.,1.,1.,1.)),('Emission Color','Emission Color',(1.,1.,1.,1.)),
    ('Emission Strength','Emission Strength',0.),('Thin Film Thickness','Thin Film Thickness',0.),('Thin Film IOR','Thin Film IOR',1.33)]
PRINCIPLED_INPUTS={name:default for name,_,default in PRINCIPLED_SOCKETS}
NODE_SPECS={
    'ShaderNodeBsdfPrincipled':('Principled BSDF','BSDF_PRINCIPLED',PRINCIPLED_SOCKETS,[('BSDF','BSDF')],dict(distribution='MULTI_GGX',subsurface_method='RANDOM_WALK')),
    'ShaderNodeOutputMaterial':('Material Output','OUTPUT_MATERIAL',[('Surface','Surface',None),('Volume','Volume',None),('Displacement','Displacement',(0.,0.,0.)),('Thickness','Thickness',0.)],[],dict(is_active_output=True,target='ALL')),
    'ShaderNodeTexCoord':('Texture Coordinate','TEX_COORD',[],[(n,n) for n in ('Generated','Normal','UV','Object','Camera','Window','Reflection')],dict(object=None,from_instancer=False)),
    'ShaderNodeMapping':('Mapping','MAPPING',[('Vector','Vector',(0.,0.,0.)),('Location','Location',(0.,0.,0.)),('Rotation','Rotation',(0.,0.,0.)),('Scale','Scale',(1.,1.,1.))],[('Vector','Vector')],dict(vector_type='POINT')),
    'ShaderNodeTexNoise':('Noise Texture','TEX_NOISE',[('Vector','Vector',(0.,0.,0.)),('W','W',0.),('Scale','Scale',5.),('Detail','Detail',2.),('Roughness','Roughness',.5),
        ('Lacunarity','Lacunarity',2.),('Offset','Offset',0.),('Gain','Gain',1.),('Distortion','Distortion',0.)],[('Factor','Fac'),('Color','Color')],dict(noise_dimensions='3D',noise_type='FBM',normalize=True)),
    'ShaderNodeMapRange':('Map Range','MAP_RANGE',[('Value','Value',1.),('From Min','From Min',0.),('From Max','From Max',1.),('To Min','To Min',0.),('To Max','To Max',1.),('Steps','Steps',4.),
        ('Vector','Vector',(0.,0.,0.)),('From Min','From_Min_FLOAT3',(0.,0.,0.)),('From Max','From_Max_FLOAT3',(1.,1.,1.)),('To Min','To_Min_FLOAT3',(0.,0.,0.)),('To Max','To_Max_FLOAT3',(1.,1.,1.)),('Steps','Steps_FLOAT3',(4.,4.,4.))],
        [('Result','Result'),('Vector','Vector')],dict(data_type='FLOAT',interpolation_type='LINEAR',clamp=True)),
    'ShaderNodeBump':('Bump','BUMP',[('Strength','Strength',1.),('Distance','Distance',.001),('Filter Width','Filter Width',.1),('Height','Height',1.),('Normal','Normal',(0.,0.,0.))],[('Normal','Normal')],dict(invert=False)),
}


class Node(Record):
    def __init__(self,bl_idname):
        name,kind,inputs,outputs,props=NODE_SPECS[bl_idname]
        super().__init__(name=name,type=kind,bl_idname=bl_idname,label='',location=(0.,0.),width=140.,hide=False,mute=False,select=False,**props)
        self.__dict__['inputs']=Sockets(Socket(self,n,i,d,False) for n,i,d in inputs)
        self.__dict__['outputs']=Sockets(Socket(self,n,i,None,True) for n,i in outputs)


class NodeLinks(list):
    def __init__(self,tree):super().__init__();self.tree=tree
    def new(self,output,input,verify_limits=True,handle_dynamic_sockets=False):
        nodes=self.tree.nodes
        if not isinstance(output,Socket) or not isinstance(input,Socket) or not output.is_output or input.is_output or output.node not in nodes or input.node not in nodes:
            raise Unsupported('node link between unsupported sockets')
        if output.node is input.node:raise Unsupported('node self link')
        # An input socket takes one link; Blender replaces the previous one.
        self[:]=[l for l in self if l.to_socket is not input]
        link=Record(from_socket=output,to_socket=input,from_node=output.node,to_node=input.node,is_valid=True,is_muted=False,is_hidden=False)
        self.append(link);return link
    def remove(self,link):super().remove(link)


class MaterialNodes(Registry):
    def __init__(self,tree):
        super().__init__(self.create);self.tree=tree
    def create(self,type):
        if type not in NODE_SPECS:raise Unsupported('custom node graph')
        node=Node(type);node.__dict__['_tree']=self.tree;return node
    def new(self,type):
        return super().new(type)
    def clear(self):
        super().clear();self.tree.links.clear()
    def remove(self,item,do_unlink=False):
        self.tree.links[:]=[l for l in self.tree.links if l.from_node is not item and l.to_node is not item]
        list.remove(self,item)
    @property
    def links(self):return self.tree.links


class NodeTree(Record):
    def __init__(self, name, inputs):
        if name=='Principled BSDF':
            super().__init__(nodes=None,links=None,type='SHADER')
            self.__dict__['links']=NodeLinks(self);self.__dict__['nodes']=MaterialNodes(self)
            p=self.nodes.new('ShaderNodeBsdfPrincipled');o=self.nodes.new('ShaderNodeOutputMaterial')
            p.location=(-200.,0.);o.location=(200.,0.)
            self.links.new(p.outputs['BSDF'],o.inputs['Surface'])
        else:
            node=Record(name=name,type='BACKGROUND',inputs=Sockets(Socket(None,k,k,v,False) for k,v in inputs.items()))
            super().__init__(nodes=Registry(None));self.nodes.append(node)


def _value(v):
    return tuple(float(x) for x in v) if isinstance(v,(list,tuple,Vector)) else v


# Principled inputs whose non-default value changes nothing unless the gating
# weight is nonzero (Blender evaluates them only inside that lobe).
PRINCIPLED_GATED={'Subsurface Radius':'Subsurface Weight','Subsurface Scale':'Subsurface Weight','Subsurface IOR':'Subsurface Weight',
    'Subsurface Anisotropy':'Subsurface Weight','Anisotropic Rotation':'Anisotropic','Transmission Dispersion Abbe Number':'Transmission Dispersion Scale',
    'Coat IOR':'Coat Weight','Coat Tint':'Coat Weight','Sheen Roughness':'Sheen Weight','Sheen Tint':'Sheen Weight','Thin Film IOR':'Thin Film Thickness'}
PRINCIPLED_MAPPED={'Base Color','Metallic','Roughness','IOR','Alpha','Specular IOR Level','Transmission Weight','Coat Weight','Coat Roughness','Emission Color','Emission Strength','Anisotropic'}
# Never read when unlinked (shading normal / default tangent / hidden weight).
PRINCIPLED_IGNORED_UNLINKED={'Normal','Tangent','Coat Normal','Weight'}


class Material(Record):
    def __init__(self, name):
        super().__init__(name=name, users=0, use_nodes=True, diffuse_color=(.8,.8,.8,1), metallic=0., roughness=.5, node_tree=NodeTree('Principled BSDF', PRINCIPLED_INPUTS))

    def __setattr__(self,key,value):
        # Blender 5.x always shades with the node tree; use_nodes is a deprecated no-op.
        if key=='use_nodes':return
        super().__setattr__(key,value)

    def dump(self):
        tree=self.node_tree;nodes=tree.nodes
        outs=[n for n in nodes if n.type=='OUTPUT_MATERIAL']
        if len(outs)!=1 or not outs[0].is_active_output or outs[0].target not in ('ALL','CYCLES'):raise Unsupported('material requires one active Material Output')
        out=outs[0]
        def link_into(sock):return next((l for l in tree.links if l.to_socket is sock),None)
        surface=link_into(out.inputs['Surface'])
        if surface is None or surface.from_node.type!='BSDF_PRINCIPLED' or surface.from_socket.identifier!='BSDF':
            raise Unsupported('material requires one connected Principled BSDF and Material Output')
        if any(link_into(out.inputs[k]) is not None for k in ('Volume','Displacement','Thickness')):raise Unsupported('material volume/displacement')
        bsdf=surface.from_node
        linked={s.name:link_into(s) for s in bsdf.inputs if link_into(s) is not None}
        q={s.name:_value(s.default_value) for s in bsdf.inputs}
        graph=self.graph(linked) if linked else None
        for name,default in PRINCIPLED_INPUTS.items():
            if name in PRINCIPLED_MAPPED or name in PRINCIPLED_IGNORED_UNLINKED or name in linked:continue
            if name in PRINCIPLED_GATED and q[PRINCIPLED_GATED[name]]==PRINCIPLED_INPUTS[PRINCIPLED_GATED[name]]:continue
            if q[name]!=_value(default):raise Unsupported(f'Principled input {name}')
        if bsdf.distribution!='MULTI_GGX':raise Unsupported('Principled distribution')
        aniso=float(q['Anisotropic'])
        # Native anisotropy: default tangent, no rotation, opaque (Cycles also stretches
        # transmission, which is not mapped).
        if aniso!=0. and (not 0.<aniso<=1. or q['Anisotropic Rotation']!=0. or q['Transmission Weight']>0.):raise Unsupported('Principled anisotropy options')
        level=float(q['Specular IOR Level']);ior=float(q['IOR'])
        if not 0.<=level<=1. or ior<1.:raise Unsupported('Principled specular IOR range')
        # Opaque dielectric: level scales normal-incidence reflection by 2*level.
        # Represent that reflectivity by an equivalent IOR, retaining default
        # IOR exactly. For transmission, IOR also controls refraction; do not
        # conflate the two and silently change the ray direction.
        if level!=.5 and q['Metallic']<1.:
            if q['Transmission Weight']>0.:raise Unsupported('non-default Specular IOR Level with transmission')
            f0=((ior-1.)/(ior+1.))**2*2.*level
            if f0>=1.:raise Unsupported('Principled specular reflectivity range')
            r=math.sqrt(f0);ior=(1.+r)/(1.-r)
        d=dict(name=self.name,base_color=q['Base Color'][:3],metallic=q['Metallic'],roughness=q['Roughness'],ior=ior,transmission=q['Transmission Weight'],
            clearcoat=q['Coat Weight'],clearcoat_roughness=q['Coat Roughness'],emission=q['Emission Color'][:3],
            emission_strength=q['Emission Strength'],alpha=q['Alpha'],anisotropic=aniso)
        if graph:d['graph']=graph
        return d

    def graph(self,linked):
        # Native subset (Cycles node math in the renderer): TexCoord.Object -> [Mapping POINT
        # scale/location] -> Noise 3D fBM normalized Fac -> [Map Range FLOAT LINEAR] ->
        # Roughness and/or -> Bump Height -> Normal. Anything else falls back.
        if set(linked)-{'Roughness','Normal'}:raise Unsupported('custom node graph')
        links=self.node_tree.links
        def into(sock):return next((l for l in links if l.to_socket is sock),None)
        def plain(node,allowed=()):
            if any(into(x) is not None for x in node.inputs if x.identifier not in allowed):raise Unsupported('custom node graph input link')
        def noise_of(link):
            if link is None or link.from_node.type!='TEX_NOISE' or link.from_socket.identifier!='Fac':raise Unsupported('custom node graph')
            return link.from_node
        g={};noises=[]
        if 'Roughness' in linked:
            l=linked['Roughness']
            if l.from_node.type=='MAP_RANGE':
                mr=l.from_node
                if l.from_socket.identifier!='Result' or mr.data_type!='FLOAT' or mr.interpolation_type!='LINEAR':raise Unsupported('Map Range mode')
                plain(mr,('Value',))
                v={k:float(mr.inputs[k].default_value) for k in ('From Min','From Max','To Min','To Max')}
                g['roughness_map']=dict(from_min=v['From Min'],from_max=v['From Max'],to_min=v['To Min'],to_max=v['To Max'],clamp=bool(mr.clamp))
                noises.append(noise_of(into(mr.inputs['Value'])))
            else:
                g['roughness_direct']=True;noises.append(noise_of(l))
        if 'Normal' in linked:
            l=linked['Normal'];b=l.from_node
            if b.type!='BUMP' or l.from_socket.identifier!='Normal' or b.invert:raise Unsupported('normal graph')
            plain(b,('Height',))
            g['bump']=dict(strength=float(b.inputs['Strength'].default_value),distance=float(b.inputs['Distance'].default_value),filter_width=float(b.inputs['Filter Width'].default_value))
            noises.append(noise_of(into(b.inputs['Height'])))
        noise=noises[0]
        if any(x is not noise for x in noises):raise Unsupported('several noise textures')
        if noise.noise_dimensions!='3D' or noise.noise_type!='FBM' or not noise.normalize or float(noise.inputs['Distortion'].default_value)!=0.:raise Unsupported('noise texture mode')
        plain(noise,('Vector',))
        loc,scale=(0.,0.,0.),(1.,1.,1.)
        src=into(noise.inputs['Vector'])
        if src is not None and src.from_node.type=='MAPPING':
            mp=src.from_node
            if src.from_socket.identifier!='Vector' or mp.vector_type!='POINT' or _value(mp.inputs['Rotation'].default_value)!=(0.,0.,0.):raise Unsupported('mapping mode')
            plain(mp,('Vector',))
            loc,scale=_value(mp.inputs['Location'].default_value),_value(mp.inputs['Scale'].default_value)
            src=into(mp.inputs['Vector'])
        # Unlinked texture vectors default to Generated coordinates (not mapped natively).
        if src is None or src.from_node.type!='TEX_COORD' or src.from_socket.identifier!='Object' or src.from_node.object is not None:raise Unsupported('texture coordinates')
        n={k:float(noise.inputs[k].default_value) for k in ('Scale','Detail','Roughness','Lacunarity')}
        g.update(mapping_location=list(loc),mapping_scale=list(scale),noise_scale=n['Scale'],detail=n['Detail'],roughness=n['Roughness'],lacunarity=n['Lacunarity'])
        return g


def face_normal(verts):
    n=Vector((0,0,0))
    for a,b in zip(verts,verts[1:]+verts[:1]):n=n+Vector(a).cross(b)
    return n.normalized()


def cone_polys(rb,rt,h,n,cap=True,cap_tris=False):
    # Blender 5.3 create_cone/primitive layout (mirrors bpy.rs blender_cone): rings
    # start at +Y, clockwise from +Z (x=r sin, y=r cos); cylinders interleave
    # bottom/top, a cone lists ring then apex, an inverted cone apex first.
    n=int(n)
    if not (3<=n<=4096) or rb<0 or rt<0 or h<=0 or (rb==0 and rt==0):raise Unsupported('cone dimensions')
    at=lambda r,i,z:Vector((r*math.sin(2*math.pi*i/n),r*math.cos(2*math.pi*i/n),z))
    verts=[];faces=[]
    if rb and rt:
        for i in range(n):verts+=[at(rb,i,-h/2),at(rt,i,h/2)]
        bot=[2*i for i in range(n)];top=[2*i+1 for i in range(n)]
        faces=[(bot[i],top[i],top[(i+1)%n],bot[(i+1)%n]) for i in range(n)]
    elif not rt:
        verts=[at(rb,i,-h/2) for i in range(n)]+[Vector((0,0,h/2))]
        bot=list(range(n));top=[]
        faces=[(i,n,(i+1)%n) for i in range(n)]
    else:
        verts=[Vector((0,0,-h/2))]+[at(rt,i,h/2) for i in range(n)]
        bot=[];top=[i+1 for i in range(n)]
        faces=[(0,i+1,(i+1)%n+1) for i in range(n)]
    if cap:
        for ids,z in ((bot,-h/2),(list(reversed(top)),h/2)):
            if len(ids)<3:continue
            if cap_tris:
                center=len(verts); verts.append(Vector((0,0,z)))
                faces.extend((center,a,b) for a,b in zip(ids,ids[1:]+ids[:1]))
            else:faces.append(tuple(ids))
    return verts,faces


def primitive_polys(kind,p):
    if kind=='cube':
        h=p[0]/2
        return [Vector((x*h,y*h,z*h)) for x,y,z in [(-1,-1,-1),(-1,-1,1),(-1,1,-1),(-1,1,1),(1,-1,-1),(1,-1,1),(1,1,-1),(1,1,1)]],[(0,1,3,2),(2,3,7,6),(6,7,5,4),(4,5,1,0),(2,6,4,0),(7,3,1,5)]
    if kind=='plane':
        h=p[0]/2;return [Vector(v) for v in ((-h,-h,0),(h,-h,0),(-h,h,0),(h,h,0))],[(0,1,3,2)]
    if kind=='cylinder': return cone_polys(p[0],p[0],p[1],p[2])
    if kind=='cone': return cone_polys(*p)
    if kind=='sphere':
        r,n,m=p; n=int(n);m=int(m)
        if r<=0 or not 3<=n<=4096 or not 3<=m<=4096 or n*m>1000000:raise Unsupported('sphere dimensions')
        v=[Vector((0,0,r))];fs=[]
        for j in range(1,m):
            a=math.pi*j/m
            for i in range(n):
                t=2*math.pi*i/n;v.append(Vector((r*math.sin(a)*math.sin(t),r*math.sin(a)*math.cos(t),r*math.cos(a))))
        end=len(v);v.append(Vector((0,0,-r)))
        # Rings run clockwise from +Y like Blender's (positions; vertex order differs).
        for i in range(n):
            j=(i+1)%n;fs.append((0,1+j,1+i))
            for k in range(m-2):fs.append((1+k*n+i,1+k*n+j,1+(k+1)*n+j,1+(k+1)*n+i))
            fs.append((end,1+(m-2)*n+i,1+(m-2)*n+j))
        return v,fs
    if kind=='torus':
        R,r,n,m=p;n=int(n);m=int(m)
        if not 3<=n<=4096 or not 3<=m<=4096 or n*m>1000000:raise Unsupported('torus dimensions')
        v=[];f=[]
        for i in range(n):
            t=2*math.pi*i/n
            for j in range(m):
                a=2*math.pi*j/m;v.append(Vector(((R+r*math.cos(a))*math.cos(t),(R+r*math.cos(a))*math.sin(t),r*math.sin(a))))
                f.append((i*m+j,((i+1)%n)*m+j,((i+1)%n)*m+(j+1)%m,i*m+(j+1)%m))
        return v,f
    raise Unsupported('primitive polygon data')


def vec_roll_to_mat3(vec,roll=0.):
    v=Vector(vec)
    if v.length<1e-12:raise Unsupported('zero-length bone')
    x,y,z=v.normalized();theta=1.+y
    if theta>1e-12:
        b=Matrix(((1.-x*x/theta,x,-x*z/theta),(-x,y,-z),(-x*z/theta,z,1.-z*z/theta)))
    else:
        b=Matrix(((-1.,0.,0.),(0.,-1.,0.),(0.,0.,1.)))
    return (Matrix.Rotation(roll,3,(x,y,z)) @ b) if abs(roll)>1e-12 else b


# Blender's legacy ("Standard") IK, ported from the R16 kernel solver so evaluated pose bones
# match Blender (and the native kernel) mid-script: crates/neoblender-kernel/src/ik.rs (Jacobian
# + SDLS, same constants, iteration and stopping rule) and the pose-tree build/apply of
# kinematics.rs, in armature space. 3x3 matrices are row-major; column i is the frame's i-th axis.
_I3=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
_PI4=math.pi/4


def _m3mul(a,b):
    return [[a[i][0]*b[0][j]+a[i][1]*b[1][j]+a[i][2]*b[2][j] for j in range(3)] for i in range(3)]


def _m3t(m):return [[m[0][0],m[1][0],m[2][0]],[m[0][1],m[1][1],m[2][1]],[m[0][2],m[1][2],m[2][2]]]
def _m3v(m,v):return [m[0][0]*v[0]+m[0][1]*v[1]+m[0][2]*v[2],m[1][0]*v[0]+m[1][1]*v[1]+m[1][2]*v[2],m[2][0]*v[0]+m[2][1]*v[1]+m[2][2]*v[2]]
def _col(m,i):return [m[0][i],m[1][i],m[2][i]]
def _cols(x,y,z):return [[x[0],y[0],z[0]],[x[1],y[1],z[1]],[x[2],y[2],z[2]]]
def _cross(a,b):return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def _vlen(v):return math.sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2])


def _vnorm(v):
    n=_vlen(v)
    return [v[0]/n,v[1]/n,v[2]/n] if n>1e-12 else [0.,0.,0.]


def _axis_angle(axis,angle):
    s=math.sin(angle);c=math.cos(angle);t=1.-c;x,y,z=axis
    return [[c+x*x*t,x*y*t-z*s,x*z*t+y*s],[x*y*t+z*s,c+y*y*t,y*z*t-x*s],[x*z*t-y*s,y*z*t+x*s,c+z*z*t]]


def _ik_rest_frame(d,roll):
    # Bone rest orientation (vec_roll_to_mat3), kernel bone_rest_frame incl. its near -Y series.
    x,y,z=_vnorm(d);theta=1.+y;alt=x*x+z*z
    if theta>6.1e-3 or alt>2.5e-4*2.5e-4:
        if theta<=6.1e-3:theta=alt*.5+alt*alt*.125
        b=_cols([1.-x*x/theta,-x,-x*z/theta],[x,y,z],[-x*z/theta,-z,1.-z*z/theta])
    else:b=_cols([-1.,0.,0.],[0.,-1.,0.],[0.,0.,1.])
    return b if roll==0. else _m3mul(_axis_angle([x,y,z],roll),b)


def _svd_thin(a,m,n):
    # One-sided Jacobi: a (m x n, m>=n, row-major) = u diag(w) v^T.
    u=list(a);v=[0.]*(n*n)
    for i in range(n):v[i*n+i]=1.
    for _ in range(64):
        rotated=False
        for p in range(n):
            for q in range(p+1,n):
                alpha=beta=gamma=0.
                for r in range(m):
                    x=u[r*n+p];y=u[r*n+q];alpha+=x*x;beta+=y*y;gamma+=x*y
                if gamma==0. or abs(gamma)<=1e-15*math.sqrt(alpha*beta):continue
                rotated=True
                zeta=(beta-alpha)/(2.*gamma)
                t=1. if zeta==0. else math.copysign(1.,zeta)/(abs(zeta)+math.sqrt(1.+zeta*zeta))
                c=1./math.sqrt(1.+t*t);s=c*t
                for r in range(m):
                    x=u[r*n+p];y=u[r*n+q];u[r*n+p]=c*x-s*y;u[r*n+q]=s*x+c*y
                for r in range(n):
                    x=v[r*n+p];y=v[r*n+q];v[r*n+p]=c*x-s*y;v[r*n+q]=s*x+c*y
        if not rotated:break
    w=[0.]*n
    for j in range(n):
        norm=0.
        for r in range(m):norm+=u[r*n+j]*u[r*n+j]
        norm=math.sqrt(norm);w[j]=norm
        if norm>0.:
            for r in range(m):u[r*n+j]/=norm
    return u,w,v


def _sdls(jac,beta,rows,dof):
    # Selectively damped least squares (Buss & Kim) joint update, as the kernel's sdls_update.
    k=min(rows,dof)
    if rows<dof:
        jt=[0.]*(dof*rows)
        for r in range(rows):
            for c in range(dof):jt[c*rows+r]=jac[r*dof+c]
        u,w,v=_svd_thin(jt,dof,rows);ju,jv=v,u
    else:ju,w,jv=_svd_thin(jac,rows,dof)
    col_norm=[]
    for c in range(dof):
        s=0.
        for r in range(0,rows,3):
            a=jac[r*dof+c];b=jac[(r+1)*dof+c];d=jac[(r+2)*dof+c];s+=math.sqrt(a*a+b*b+d*d)
        col_norm.append(s)
    dtheta=[0.]*dof;tmp=[0.]*dof
    for i,wi in enumerate(w):
        if wi<=1e-10:continue
        inv=1./wi;alpha=0.;n_sum=0.
        for r in range(0,rows,3):
            u0=ju[r*k+i];u1=ju[(r+1)*k+i];u2=ju[(r+2)*k+i]
            alpha+=u0*beta[r]+u1*beta[r+1]+u2*beta[r+2]
            n_sum+=math.sqrt(u0*u0+u1*u1+u2*u2)
        alpha*=inv;m_sum=0.;max_change=0.
        for c in range(dof):
            vc=jv[c*k+i];m_sum+=abs(vc)*col_norm[c];tmp[c]=vc*alpha;max_change=max(max_change,abs(tmp[c]))
        m_sum*=inv
        gamma=_PI4*n_sum/m_sum if n_sum<m_sum else _PI4
        damp=gamma/max_change if gamma<max_change else 1.
        for c in range(dof):dtheta[c]+=.8*min(damp,1.)*tmp[c]
    max_angle=0.
    for d in dtheta:max_angle=max(max_angle,abs(d))
    if max_angle>_PI4:
        s=_PI4/(_PI4+max_angle);dtheta=[d*s for d in dtheta]
    return dtheta


def _ik_solve(segs,goals,max_iterations=500):
    # segs: [parent, start, rest, basis, length] (parents first); goals: (tip segment, position).
    # Returns each segment's basis change (FK basis -> solved basis). Kernel ik::solve without poles.
    reach=[_vlen(s[1])+s[4] for s in segs]
    tasks=[]
    for tip,pos in goals:
        path=[tip];cur=tip
        while segs[cur][0] is not None:cur=segs[cur][0];path.append(cur)
        clamp=0.
        for s in path:clamp+=reach[s]
        tasks.append([tip,pos,1./len(goals),clamp/(2.*len(path)),path])
    total=0.
    for r in reach:total+=r
    scale=1. if total==0. else struct.unpack('f',struct.pack('f',1./total))[0]
    start=[[x*scale for x in s[1]] for s in segs];length=[s[4]*scale for s in segs]
    for t in tasks:t[1]=[x*scale for x in t[1]];t[3]*=scale
    basis=[s[3] for s in segs];orig=list(basis);n=len(segs)
    rows=3*len(tasks);dof=3*n;jac=[0.]*(rows*dof);beta=[0.]*rows
    gs=[None]*n;gr=[None]*n;ge=[None]*n
    for iteration in range(max_iterations):
        for i,s in enumerate(segs):
            if s[0] is None:prot=_I3;pend=(0.,0.,0.)
            else:prot=gr[s[0]];pend=ge[s[0]]
            p=_m3v(prot,start[i]);gs[i]=[pend[0]+p[0],pend[1]+p[1],pend[2]+p[2]]
            gr[i]=_m3mul(_m3mul(prot,s[2]),basis[i])
            ge[i]=[gs[i][j]+gr[i][j][1]*length[i] for j in range(3)]
        for t,(tip,goal,weight,clamp,path) in enumerate(tasks):
            end=ge[tip];err=[goal[0]-end[0],goal[1]-end[1],goal[2]-end[2]];l=_vlen(err)
            if l>clamp:err=[x*(clamp/l) for x in err]
            beta[3*t:3*t+3]=[x*weight for x in err]
            for s in path:
                lever=[gs[s][0]-end[0],gs[s][1]-end[1],gs[s][2]-end[2]]
                for a in range(3):
                    d=_cross(lever,[gr[s][0][a]*weight,gr[s][1][a]*weight,gr[s][2][a]*weight]);c=3*s+a
                    jac[3*t*dof+c]=d[0];jac[(3*t+1)*dof+c]=d[1];jac[(3*t+2)*dof+c]=d[2]
        dtheta=_sdls(jac,beta,rows,dof)
        for s in range(n):
            dq=dtheta[3*s:3*s+3];angle=_vlen(dq)
            if angle>=1e-20:basis[s]=_m3mul(basis[s],_axis_angle([x/angle for x in dq],angle))
        norm=0.
        for d in dtheta:norm=max(norm,abs(d))
        if norm<1e-3 and iteration>10:break
    return [_m3mul(_m3t(o),b) for o,b in zip(orig,basis)]


def _ik_trees(parent,targets):
    # Kernel build_ik_trees: Blender's pose trees (chains sharing a root merge when the root's
    # tree has a target outside the new chain), in evaluation order. targets: (tip, chain_count).
    in_chain=[False]*len(parent);by_root={}
    for ti,(tip,count) in enumerate(targets):
        chain=[];cur=tip
        while cur is not None:
            in_chain[cur]=True;chain.append(cur)
            if len(chain)==count or len(chain)>255:break
            cur=parent[cur]
        seg=len(chain);trees=by_root.setdefault(chain[-1],[]);merge=None
        for k,tree in enumerate(trees):
            for tp,_ in tree[2]:
                b=tree[0][tp]
                if in_chain[b]:in_chain[b]=False
                else:merge=k;break
            if merge is not None:break
        in_chain[tip]=False
        if merge is None:
            trees.append([chain[::-1],[None]+list(range(seg-1)),[(seg-1,ti)]]);continue
        tree=trees.pop(merge);total=len(tree[0]);size=min(seg,total);a=i=0
        while a<size and i<total:
            while i<total and tree[0][i]!=chain[seg-a-1]:i+=1
            if i>=total:break
            while a<size and i<total and tree[0][i]==chain[seg-a-1]:a+=1;i+=1
        extra=seg-a
        tree[2].append((max(total+extra-1,0),ti))
        if extra>0:
            attach=parent[chain[extra-1]]
            p=next((p for p in range(max(a-1,0),total) if tree[0][p]==attach),max(a-1,0))
            for j in range(extra):
                tree[0].append(chain[extra-j-1]);tree[1].append(p if j==0 else total+j-1)
        trees.append(tree)
    return [t for root in sorted(by_root) for t in by_root[root]]


def _ik_pose(bones,bases,iks):
    """Pose of an armature in armature space: FK from the pose bases, then every IK tree solved
    with the legacy solver and applied like the kernel's solve_ik_tree. bones: (parent index,
    rest frame, head, tail, length), parents first; bases: 3x3 pose rotations; iks: (tip,
    chain_count, target position) sorted by tip. Returns per bone (frame, head, tail)."""
    n=len(bones);F=[None]*n;head=[None]*n;tail=[None]*n
    for i,(p,R,h,_,L) in enumerate(bones):
        if p is None:F[i]=_m3mul(R,bases[i]);head[i]=list(h)
        else:
            pR=_m3t(bones[p][1]);F[i]=_m3mul(_m3mul(F[p],_m3mul(pR,R)),bases[i])
            off=_m3v(F[p],_m3v(pR,[h[j]-bones[p][2][j] for j in range(3)]))
            head[i]=[head[p][j]+off[j] for j in range(3)]
        tail[i]=[head[i][j]+F[i][j][1]*L for j in range(3)]
    parent=[b[0] for b in bones];rest=[b[1] for b in bones]
    for tree_bones,tree_parent,tree_targets in _ik_trees(parent,[(t,c) for t,c,_ in iks]):
        old_F=list(F);old_head=[list(h) for h in head]
        root=tree_bones[0]
        space=_I3
        if parent[root] is not None:
            pf=old_F[parent[root]];y=_vnorm(_col(pf,1));x0=_col(pf,0);d=x0[0]*y[0]+x0[1]*y[1]+x0[2]*y[2]
            x=_vnorm([x0[j]-y[j]*d for j in range(3)]);space=_cols(x,y,_cross(x,y))
        spaceT=_m3t(space);origin=old_head[root]
        segs=[]
        for a,b in enumerate(tree_bones):
            p=parent[b]
            if p is not None and a>0:
                pose_p=old_F[p];rest_p=rest[p];start=_m3v(_m3t(old_F[p]),[old_head[b][j]-tail[p][j] for j in range(3)])
            else:pose_p=space;rest_p=rest[p] if p is not None else _I3;start=[0.,0.,0.]
            r=_m3mul(_m3t(rest_p),rest[b])
            segs.append([tree_parent[a],start,r,_m3mul(_m3mul(_m3t(r),_m3t(pose_p)),old_F[b]),bones[b][4]])
        goals=[(tip,_m3v(spaceT,[iks[t][2][j]-origin[j] for j in range(3)])) for tip,t in tree_targets]
        change=[None]*n
        for b,c in zip(tree_bones,_ik_solve(segs,goals,500)):change[b]=c
        moved=[False]*n
        for b in range(n):
            p=parent[b];follow=p is not None and moved[p]
            if change[b] is None and not follow:continue
            f=old_F[b]
            if follow:
                carry=_m3mul(F[p],_m3t(old_F[p]));f=_m3mul(carry,f)
                off=_m3v(carry,[old_head[b][j]-old_head[p][j] for j in range(3)])
                head[b]=[head[p][j]+off[j] for j in range(3)]
            if change[b] is not None:f=_m3mul(f,change[b])
            F[b]=f;moved[b]=True
            tail[b]=[head[b][j]+f[j][1]*bones[b][4] for j in range(3)]
    return [(F[i],head[i],tail[i]) for i in range(n)]


_IK_MEMO={}
def _ik_pose_cached(bones,bases,iks):
    key=(tuple((b[0],tuple(map(tuple,b[1])),tuple(b[2]),b[4]) for b in bones),tuple(tuple(map(tuple,m)) for m in bases),tuple((t,c,tuple(p)) for t,c,p in iks))
    if key not in _IK_MEMO:_IK_MEMO[key]=_ik_pose(bones,bases,iks)
    return _IK_MEMO[key]


def _quat_m3(q):
    w,x,y,z=q;n=math.sqrt(w*w+x*x+y*y+z*z)
    if n<1e-12:raise Unsupported('zero pose bone quaternion')
    w,x,y,z=w/n,x/n,y/n,z/n
    return [[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]]


class EditBone(Record):
    def __init__(self,name):
        super().__init__(name=name,head=Vector((0,0,0)),tail=Vector((0,1,0)),roll=0.,parent=None,use_connect=False)


class Bone(Record):
    def __init__(self,name,head,tail,roll=0.,parent=None,use_connect=False):
        h=Vector(head);t=Vector(tail);d=t-h;length=d.length
        m4=vec_roll_to_mat3(d,roll).to_4x4()
        for i in range(3):m4[i][3]=h[i]
        super().__init__(name=name,head=h,tail=t,head_local=h.copy(),tail_local=t.copy(),roll=float(roll),parent=parent,use_connect=bool(use_connect),length=length,matrix_local=m4)


class IKConstraint(Record):
    def __init__(self,type):
        if type!='IK':raise Unsupported(f'pose bone constraint {type}')
        super().__init__(name='IK',type=type,target=None,subtarget='',pole_target=None,pole_subtarget='',chain_count=0,use_tail=True,use_stretch=False,iterations=500,influence=1.,mute=False)


class PoseBone(Record):
    def __init__(self,name,bone,parent=None):
        super().__init__(name=name,bone=bone,parent=parent,constraints=Registry(IKConstraint),lock_ik_x=False,lock_ik_y=False,lock_ik_z=False,rotation_mode='QUATERNION',
            location=Vector((0.,0.,0.)),rotation_quaternion=Quaternion(),rotation_euler=Euler(),scale=Vector((1.,1.,1.)))
        self.__dict__['_tracks']={};self.__dict__['_owner']=None

    def __setattr__(self,key,value):
        # Blender converts the stored rotation when the mode changes; only unrotated bones may switch.
        if key=='rotation_mode' and value!=self.rotation_mode and not self.at_rest():raise Unsupported('rotation mode change of a posed bone')
        super().__setattr__(key,value)

    def at_rest(self):
        return not self._tracks and list(self.location)==[0,0,0] and list(self.scale)==[1,1,1] and list(self.rotation_quaternion)==[1,0,0,0] and list(self.rotation_euler)==[0,0,0]

    def basis_rotation(self):
        if list(self.location)!=[0,0,0] or list(self.scale)!=[1,1,1]:raise Unsupported('pose bone location/scale')
        if self.rotation_mode=='QUATERNION':return _quat_m3(self.rotation_quaternion)
        if self.rotation_mode=='XYZ':return [list(r) for r in Euler(self.rotation_euler).to_matrix()]
        if list(self.rotation_euler)!=[0,0,0]:raise Unsupported('pose bone rotation mode')
        return [list(r) for r in _I3]

    def keyframe_insert(self,data_path,frame,index=-1):
        # Quaternion keys only; the export path checks them against the IK-evaluated pose.
        if data_path!='rotation_quaternion' or index!=-1 or self.rotation_mode!='QUATERNION' or self._owner is None:raise Unsupported('pose bone keyframe channel')
        interpolation=Object.keyframe_interpolation.keyframe_new_interpolation_type
        if interpolation not in ('BEZIER','LINEAR','CONSTANT'):raise Unsupported('keyframe interpolation preference')
        self._tracks.setdefault(data_path,{})[float(frame)]=Record(value=list(self.rotation_quaternion),interpolation=interpolation,index=index)
        owner=self._owner
        if '_action' not in owner.__dict__:
            owner.__dict__['_action']=Record(name=owner.name+'Action',users=1,_fcurves=[],slot=Record())
            Object.action_registry.append(owner.__dict__['_action'])
        return True

    @property
    def matrix(self):
        # Armature-space pose matrix of the last depsgraph evaluation (FK + Blender legacy IK).
        if self._owner is None:raise Unsupported('PoseBone.matrix')
        F,h,_=self._owner.evaluated_pose()[self.name]
        return Matrix([[*F[0],h[0]],[*F[1],h[1]],[*F[2],h[2]],[0.,0.,0.,1.]])


class EvaluatedPoseBone:
    """Read-only pose bone of an evaluated armature (Object.evaluated_get)."""
    __slots__=('_pb','_bones')
    def __init__(self,pb,bones):object.__setattr__(self,'_pb',pb);object.__setattr__(self,'_bones',bones)
    name=property(lambda s:s._pb.name)
    bone=property(lambda s:s._pb.bone)
    matrix=property(lambda s:s._pb.matrix)
    parent=property(lambda s:None if s._pb.parent is None else s._bones[s._pb.parent.name])
    def __setattr__(self,key,value):raise Unsupported(f'evaluated PoseBone.{key} assignment')
    def __getattr__(self,key):raise Unsupported(f'evaluated PoseBone.{key}')


def _sample_keys(points,frame,smooth_two_keys):
    keys=sorted(points.items())
    if frame<=keys[0][0]:return keys[0][1].value
    if frame>=keys[-1][0]:return keys[-1][1].value
    if frame in points:return points[frame].value
    i=next(i for i,(f,_) in enumerate(keys) if f>frame)-1
    fa,a=keys[i];fb,b=keys[i+1];t=(frame-fa)/(fb-fa)
    if a.interpolation=='CONSTANT':t=0
    elif a.interpolation=='BEZIER' and len(keys)==2 and smooth_two_keys:
        # Two auto-clamped keys with constant extrapolation have flat handles a third of the
        # way in, so x(u)=u and the curve is smoothstep (the kernel's 'bezier' easing).
        t=t*t*(3.-2.*t)
    elif a.interpolation!='LINEAR':raise Unsupported('frame_set between nonlinear keys')
    return [x+(y-x)*t for x,y in zip(a.value,b.value)]


class Armature(Record):
    def __init__(self,name):
        super().__init__(name=name,users=0,kind='ARMATURE',edit_bones=Registry(EditBone),bones=Registry(Bone))

    def sync_bones(self):
        built=[]
        by_name={}
        for eb in self.edit_bones:
            b=Bone(eb.name,eb.head,eb.tail,eb.roll,None,eb.use_connect)
            built.append((eb,b));by_name[b.name]=b
        for eb,b in built:
            if eb.parent is not None:
                if eb.parent.name not in by_name:raise Unsupported('bone parent missing from armature')
                b.parent=by_name[eb.parent.name]
        self.bones.clear();self.bones.extend(b for _,b in built)


class VertexGroup(Record):
    def __init__(self,name):
        super().__init__(name=name,weights={})
    def add(self,index,weight,type='REPLACE'):
        if type not in ('REPLACE','ADD') or not 0.<=float(weight)<=1.:raise Unsupported('vertex group weight options')
        w=float(weight)
        for i in index:
            idx=int(i)
            self.weights[idx]=w if type=='REPLACE' else min(1.,self.weights.get(idx,0.)+w)


class Mesh(Record):
    def __init__(self,name,primitive=None):
        super().__init__(name=name,users=0,kind='MESH',primitive=primitive,_verts=[],faces=[],materials=[],smooth=False,operations=[],polygon_flags=None,sharp_edges=[],smooth_angle=None)

    def from_pydata(self,vertices,edges,faces):
        if edges: raise Unsupported('loose edges in from_pydata')
        self.primitive=None; self._verts=[Vector(v) for v in vertices]; self.faces=list(faces); self.polygon_flags=None; self.smooth=False; self.operations=[]; self.sharp_edges=[]

    def polygon_geometry(self):
        v,f=primitive_polys(*self.primitive) if self.primitive else (self._verts,self.faces)
        v=[Vector(p) for p in v]
        for op in self.operations:
            if op['type']=='AFFINE':m=Matrix(op['matrix'])
            elif op['type']=='TRANSFORM':m=matrix_trs(op['location'],op['rotation'],op['scale'])
            else:raise Unsupported('polygon access after topology-changing modifier')
            v=[m @ p for p in v]
        return v,f

    @property
    def vertices(self):
        v,_=self.polygon_geometry()
        return [Record(co=p,index=i) for i,p in enumerate(v)]

    def transform(self,matrix,shape_keys=False):
        if shape_keys:raise Unsupported('mesh shape keys')
        m=Matrix(matrix).to_4x4()
        if any(abs(a-b)>1e-12 for a,b in zip(m[3],[0,0,0,1])):raise Unsupported('non-affine mesh transform')
        self.operations.append(dict(type='AFFINE',matrix=m))
        if self.polygon_flags is not None:
            v,f=self.polygon_geometry()
            for p,face in zip(self.polygon_flags,f):p.normal=face_normal([v[i] for i in face])

    def update(self):
        pass

    def validate(self, verbose=False):
        if any(len(f)<3 or any(i<0 or i>=len(self._verts) for i in f) for f in self.faces):
            raise Unsupported('invalid mesh')
        return False

    @property
    def polygons(self):
        if self.polygon_flags is None:
            v,f=self.polygon_geometry()
            self.polygon_flags=[Record(use_smooth=self.smooth,vertices=tuple(face),normal=face_normal([v[i] for i in face]),index=i) for i,face in enumerate(f)]
        return self.polygon_flags

    def set_sharp_from_angle(self,angle=math.pi):
        # Blender: sharp_edge = dihedral angle above the threshold (replacing the
        # previous attribute); face smooth flags are untouched. Validated for
        # uniformly smooth meshes only, where no sharp_face tagging interferes.
        flags={p.use_smooth for p in self.polygon_flags} if self.polygon_flags is not None else {self.smooth}
        if flags!={True}:raise Unsupported('set_sharp_from_angle on flat faces')
        if not 0<=angle<=math.pi:raise Unsupported('invalid sharp angle')
        v,faces=self.polygon_geometry()
        normals=[face_normal([v[i] for i in f]) for f in faces];edges={}
        for i,f in enumerate(faces):
            for a,b in zip(f,f[1:]+f[:1]):edges.setdefault(tuple(sorted((a,b))),[]).append(i)
        self.sharp_edges=sorted(e for e,adj in edges.items() if len(adj)==2 and normals[adj[0]].angle(normals[adj[1]])>angle+1e-7)

    def smoothing(self):
        flags={p.use_smooth for p in self.polygon_flags} if self.polygon_flags is not None else {self.smooth}
        return len(flags)==1 and next(iter(flags),False)


class PolyPoints(list):
    def __init__(self):
        super().__init__([Record(co=Vector((0,0,0,1)),radius=1.,tilt=0.)])
    def add(self,count):
        if not isinstance(count,int) or count<0 or len(self)+count>4096:raise Unsupported('curve point count')
        self.extend(Record(co=Vector((0,0,0,1)),radius=1.,tilt=0.) for _ in range(count))


class SplineList(list):
    def new(self,type):
        if type!='POLY':raise Unsupported('only POLY curve conversion is native')
        spline=Record(type=type,points=PolyPoints(),use_cyclic_u=False,use_smooth=True)
        self.append(spline);return spline


class Curve(Record):
    def __init__(self,name,type):
        if type!='CURVE':raise Unsupported('curve type')
        super().__init__(name=name,kind='CURVE',users=0,dimensions='3D',
            bevel_depth=0.,bevel_resolution=4,use_fill_caps=False,splines=SplineList(),materials=[],
            twist_mode='MINIMUM',resolution_u=12)
    def mesh_geometry(self):
        # Blender's poly bevel samples a circular section at each control
        # point, orthogonal to the normalized tangent bisector, with minimum
        # twist between successive tangents. Support the validated cardinal
        # initial frame and full circular section; other twist modes fall back.
        if self.dimensions!='3D' or self.twist_mode!='MINIMUM' or len(self.splines)!=1 or not self.use_fill_caps:
            raise Unsupported('curve requires one capped 3D POLY spline with minimum twist')
        sp=self.splines[0];r=float(self.bevel_depth);n=4+2*self.bevel_resolution
        if not isinstance(n,int) or not 4<=n<=128 or n%4 or r<=0 or sp.use_cyclic_u or len(sp.points)<2:
            raise Unsupported('unvalidated curve section, radius or topology')
        if any(len(p.co)!=4 or p.co.w!=1 or p.radius!=1 or p.tilt!=0 for p in sp.points):
            raise Unsupported('weighted or tilted curve point')
        centers=[Vector(p.co[:3]) for p in sp.points]
        ds=[b-a for a,b in zip(centers,centers[1:])]
        if any(d.length<=2*r for d in ds):raise Unsupported('overlapping short curve segments')
        dirs=[d.normalized() for d in ds]
        tangents=[dirs[0]]
        for a,b in zip(dirs,dirs[1:]):
            if a.dot(b)<-0.999:raise Unsupported('degenerate curve reversal')
            tangents.append((a+b).normalized())
        tangents.append(dirs[-1])
        if sum(abs(x)>1e-8 for x in tangents[0])!=1 or abs(tangents[0].z)>1e-8:
            raise Unsupported('unvalidated initial curve bevel frame')
        u=Vector((0,0,1));v=tangents[0].cross(u);verts=[];faces=[]
        for i,(center,tangent) in enumerate(zip(centers,tangents)):
            if i:
                q=tangents[i-1].rotation_difference(tangent);u=q @ u;v=q @ v
            verts.extend(center+r*(math.cos(2*math.pi*j/n)*u+math.sin(2*math.pi*j/n)*v) for j in range(n))
        for i in range(len(centers)-1):
            for j in range(n):
                # Blender's converted POLY bevel starts each quad on the
                # next ring vertex; its fixed split is the other diagonal.
                # Non-planar bends then preserve the actual surface/volume.
                k=(j+1)%n
                a,b,c,d=i*n+j,i*n+k,(i+1)*n+k,(i+1)*n+j
                faces.extend(((a,b,d),(b,c,d)))
        # Blender conversion duplicates the cap ring, preserving flat normals
        # at the junction; don't weld those vertices or claim closed topology.
        first=len(verts);verts.extend(v.copy() for v in verts[:n]);faces.append(tuple(reversed(range(first,first+n))))
        last=len(verts);start=(len(centers)-1)*n
        verts.extend(v.copy() for v in verts[start:start+n]);faces.append(tuple(range(last,last+n)))
        return verts,faces,sp.use_smooth


class Modifier(Record):
    def __init__(self,name,type):
        if type == 'BEVEL': fields=dict(width=.1,segments=1,limit_method='ANGLE',angle_limit=math.radians(30),affect='EDGES',profile=.5,offset_type='OFFSET',use_clamp_overlap=True)
        elif type == 'ARRAY': fields=dict(count=2,use_relative_offset=True,relative_offset_displace=Vector((1,0,0)),use_constant_offset=False,constant_offset_displace=Vector((0,0,0)))
        elif type == 'DECIMATE': fields=dict(ratio=1.,decimate_type='COLLAPSE')
        elif type == 'SOLIDIFY': fields=dict(thickness=.01,offset=-1.,use_even_offset=False,use_rim=True)
        elif type == 'BOOLEAN': fields=dict(operation='DIFFERENCE',object=None,solver='EXACT',operand_type='OBJECT',use_self=False,use_hole_tolerant=False)
        elif type == 'ARMATURE': fields=dict(object=None,use_vertex_groups=True,use_bone_envelopes=False)
        else: raise Unsupported(f'modifier {type}')
        super().__init__(name=name,type=type,**fields)

    def __setattr__(self,key,value):
        if key=='use_clamp_overlap':self.__dict__['_clamp_explicit']=True
        super().__setattr__(key,value)
    def dump(self):
        d=self.__dict__.copy()
        if self.type=='BEVEL' and (self.limit_method not in ('ANGLE','NONE') or self.affect!='EDGES' or self.profile!=.5 or self.offset_type!='OFFSET'): raise Unsupported('bevel selection')
        if self.type=='SOLIDIFY' and (self.offset!=-1 or not self.use_rim): raise Unsupported('solidify offset/rim')
        if self.type=='DECIMATE' and self.decimate_type!='COLLAPSE': raise Unsupported('decimate type')
        return d


class FCurve(Record):
    def __init__(self,path,points):
        super().__init__(data_path=path,points=points,extrapolation='CONSTANT')
    @property
    def keyframe_points(self):return [p for _,p in sorted(self.points.items())]
    def update(self):
        # Control points are stored in a frame-indexed mapping; reads are sorted.
        # No coordinate/handle mutations are exposed by this subset.
        pass


class Animated(Record):
    """One action slot per ID. A camera object and its data own separate actions."""
    def _insert_key(self,data_path,frame,index,value):
        interpolation=Object.keyframe_interpolation.keyframe_new_interpolation_type
        if interpolation not in ('BEZIER','LINEAR','CONSTANT'):raise Unsupported('keyframe interpolation preference')
        if '_action' not in self.__dict__:
            action=Record(name=self.name+'Action',users=1,_fcurves=[],slot=Record())
            self.__dict__['_action']=Object.action_registry._append_unique(action)
            self.__dict__['_curve_views']={}
        if data_path not in self.tracks:
            self.tracks[data_path]={}
            curve=FCurve(data_path,self.tracks[data_path])
            self._curve_views[data_path]=curve
            self._action._fcurves.append(curve)
        points=self.tracks[data_path]
        if points and next(iter(points.values())).index!=index:raise Unsupported('mixed keyframe component indices')
        points[float(frame)]=Record(value=value,interpolation=interpolation,index=index)
        return True

    @property
    def animation_data(self):
        if self.type=='ARMATURE' and any(pb._tracks for pb in self.pose.bones):raise Unsupported('armature action access')
        if not self.tracks:return None
        return Record(action=self._action,action_slot=self._action.slot)


class CameraDOFSettings(Record):
    def __init__(self,owner):
        super().__init__(id_data=owner,use_dof=False,focus_object=None,focus_distance=10.,aperture_fstop=2.8)

    def __setattr__(self,key,value):
        if key=='id_data' or (key=='focus_object' and value is not None):
            raise Unsupported(f'camera dof.{key}')
        if key=='use_dof':
            if value not in (True,False):raise Unsupported('camera dof.use_dof boolean')
            value=bool(value)
        if key in ('focus_distance','aperture_fstop'):value=_optic_value('dof.'+key,value)
        super().__setattr__(key,value)

    def keyframe_insert(self,data_path,**kwargs):
        return self.id_data.keyframe_insert('dof.'+data_path,**kwargs)


def _optic_value(path,value):
    # Reject values that Blender would clamp or the native renderer cannot represent.
    minimum={'lens':1.,'dof.focus_distance':2.0 ** -126,'dof.aperture_fstop':.1}[path]
    if not isinstance(value,(int,float)) or not minimum<=value<=3.4028234663852886e38:
        raise Unsupported(f'invalid camera {path}')
    return float(value)


class CameraData(Animated):
    def __init__(self,name,scene):
        super().__init__(name=name,users=0,kind='CAMERA',lens=50.,lens_unit='MILLIMETERS',sensor_fit='AUTO',
            sensor_width=36.,type='PERSP',clip_start=.1,clip_end=1000.,dof=CameraDOFSettings(self),tracks={},_scene=scene)

    def __setattr__(self,key,value):
        if key=='dof':raise Unsupported('camera dof replacement')
        if key=='lens':value=_optic_value(key,value)
        super().__setattr__(key,value)

    def _property(self,path):
        if path=='lens':return self,'lens'
        if path in ('dof.focus_distance','dof.aperture_fstop'):return self.dof,path[4:]
        raise Unsupported(f'camera data keyframe channel {path}')

    def keyframe_insert(self,data_path,*,frame=None,index=-1,**kwargs):
        if index!=-1 or kwargs:raise Unsupported('camera scalar keyframe options')
        if frame is None:frame=self._scene.frame_current
        if not isinstance(frame,(int,float)) or not math.isfinite(frame):raise Unsupported('invalid camera key time')
        owner,key=self._property(data_path)
        return self._insert_key(data_path,frame,index,[getattr(owner,key)]*3)

    def evaluate_frame(self,frame):
        for path,points in self.tracks.items():
            owner,key=self._property(path)
            setattr(owner,key,_sample_keys(points,frame,self._curve_views[path].extrapolation=='CONSTANT')[0])

    def dump(self):
        if self.lens_unit!='MILLIMETERS' or self.sensor_fit!='AUTO':raise Unsupported('camera lens unit')
        if self.tracks and self._action._fcurves!=list(self._curve_views.values()):
            raise Unsupported('camera action curve removal or replacement')
        tracks={}
        for path,points in self.tracks.items():
            if path.startswith('dof.') and not self.dof.use_dof:
                raise Unsupported('camera DOF keyframes require dof.use_dof=True')
            fc=self._curve_views[path]
            if fc.data_path!=path or fc.extrapolation!='CONSTANT':
                raise Unsupported('camera FCurve path or extrapolation')
            keys=sorted(points.items())
            if any(p.interpolation not in ('LINEAR','CONSTANT','BEZIER') for _,p in keys):
                raise Unsupported(f'unsupported camera {path} interpolation')
            # Two default auto-clamped keys match smoothstep. With more keys,
            # neighbouring handles affect interior slopes the IR cannot infer.
            if len(keys)>2 and any(p.interpolation=='BEZIER' for _,p in keys[:-1]):
                raise Unsupported(f'multi-key Bezier camera {path} curve')
            tracks[path]=[dict(frame=f,value=p.value,interpolation=p.interpolation) for f,p in keys]
        # Keep ID metadata for the deferred-export snapshot, excluding Python references.
        data={k:v for k,v in self.__dict__.items() if not k.startswith('_') and k not in ('tracks','dof')}
        data['dof']=dict(use_dof=self.dof.use_dof,focus_distance=self.dof.focus_distance,
                         aperture_fstop=self.dof.aperture_fstop)
        return data,tracks


class Depsgraph(Record):
    pass


class EvaluatedObject(Record):
    pass


class TrackConstraint(Record):
    def __init__(self,type):
        if type!='TRACK_TO':raise Unsupported('unsupported object constraint')
        super().__init__(name='Track To',type=type,target=None,track_axis='TRACK_NEGATIVE_Z',up_axis='UP_Y',use_target_z=False,influence=1.,owner_space='WORLD',target_space='WORLD',mute=False)


class Object(Animated):
    keyframe_interpolation = "BEZIER"
    action_registry = None
    def __init__(self,name,object_data=None):
        kind=object_data.kind if object_data is not None else 'EMPTY'
        pose=Record(bones=Registry(PoseBone)) if kind=='ARMATURE' else None
        super().__init__(name=name,data=object_data,type=kind,location=Vector((0,0,0)),rotation_euler=Euler(),rotation_quaternion=Quaternion(),rotation_mode='XYZ',
            scale=Vector((1,1,1)),modifiers=Registry(Modifier),constraints=Registry(TrackConstraint),vertex_groups=Registry(VertexGroup),pose=pose,hide_render=False,selected=False,linked=False, tracks={},parent=None,parent_type='OBJECT',parent_bone='',matrix_parent_inverse=Matrix.Identity(4),evaluated_world=Matrix.Identity(4),empty_display_type='PLAIN_AXES',empty_display_size=1.)
        if self.type not in ('FACTORY','EMPTY'):object_data.users+=1

    def sync_pose(self):
        if self.type!='ARMATURE':return
        old={pb.name:pb for pb in self.pose.bones}
        new_bones=[]
        by_name={}
        for b in self.data.bones:
            pb=old.get(b.name)
            if pb is None:pb=PoseBone(b.name,b)
            else:pb.bone=b;pb.parent=None
            new_bones.append((b,pb));by_name[b.name]=pb
        for b,pb in new_bones:
            if b.parent is not None:pb.parent=by_name.get(b.parent.name)
            pb.__dict__['_owner']=self
        self.pose.bones.clear();self.pose.bones.extend(pb for _,pb in new_bones)

    def pose_key(self):
        # Every input of the armature's evaluated pose, read without evaluating (never raises):
        # update_world records it; pose reads require it unchanged since that depsgraph update.
        t=lambda v:tuple(v)
        def obj(o):return id(o) if not isinstance(o,Object) else (id(o),t(o.location),t(o.rotation_euler),t(o.rotation_quaternion),o.rotation_mode,t(o.scale),id(o.parent),o.parent_type,len(o.constraints),bool(o.tracks))
        return (obj(self),tuple((b.name,id(b.parent),t(b.head_local),t(b.tail_local),b.roll) for b in self.data.bones),
            tuple((pb.name,id(pb.bone),id(pb.parent),pb.rotation_mode,t(pb.location),t(pb.rotation_quaternion),t(pb.rotation_euler),t(pb.scale),pb.lock_ik_x,pb.lock_ik_y,pb.lock_ik_z,
                   tuple((c.type,obj(c.target),c.subtarget,id(c.pole_target),c.pole_subtarget,c.chain_count,c.use_tail,c.use_stretch,c.iterations,c.influence,c.mute) for c in pb.constraints)) for pb in self.pose.bones))

    def pose_spec(self):
        """Armature-space inputs of the legacy IK pose: (names, bones, bases, [(tip, chain, target)]).
        Raises for anything the port (and the native kernel) does not model."""
        if self.type!='ARMATURE' or self.parent is not None or self.tracks or self.constraints:raise Unsupported('pose of a parented/animated/constrained armature')
        bones=list(self.data.bones);pbs=list(self.pose.bones)
        if [b.name for b in bones]!=[pb.name for pb in pbs] or any(pb.bone is not b for b,pb in zip(bones,pbs)):raise Unsupported('pose out of sync with armature bones')
        index={b.name:i for i,b in enumerate(bones)}
        if len(index)!=len(bones):raise Unsupported('duplicate bone names')
        spec=[]
        for i,b in enumerate(bones):
            p=index[b.parent.name] if b.parent is not None else None
            if p is not None and p>=i:raise Unsupported('pose evaluation needs parent bones before children')
            h=list(b.head_local);d=[x-y for x,y in zip(b.tail_local,h)];l=_vlen(d)
            if l<1e-9 or 1.+d[1]/l<=6.1e-3:raise Unsupported('zero-length or -Y bone in pose evaluation')
            spec.append((p,_ik_rest_frame(d,float(b.roll)),h,list(b.tail_local),max(l,1e-6)))
        bases=[pb.basis_rotation() for pb in pbs]
        world=self.world_matrix()
        _,_,s=decompose_trs(world)
        if max(s)-min(s)>1e-9*max(s):raise Unsupported('nonuniform armature scale in pose evaluation')
        iks=[]
        for i,pb in enumerate(pbs):
            active=[c for c in pb.constraints if not c.mute and c.target is not None]
            if len(active)>1:raise Unsupported('several IK constraints on one bone')
            for c in active:
                if c.subtarget or c.pole_target is not None or not c.use_tail or c.use_stretch or abs(c.influence-1.)>1e-6 or c.iterations!=500:raise Unsupported('unmapped IK constraint options')
                tgt=c.target
                if not isinstance(tgt,Object) or tgt.type!='EMPTY' or not tgt.linked or tgt.parent is not None or tgt.constraints or any(ch!='location' for ch in tgt.tracks):
                    raise Unsupported('IK target requires unparented linked empty')
                cnt=int(c.chain_count);cur=pb;n=0
                while cur is not None and (cnt==0 or n<cnt):
                    if cur.lock_ik_x or cur.lock_ik_y or cur.lock_ik_z:raise Unsupported('locked IK axis inside active IK chain')
                    cur=cur.parent;n+=1
                iks.append((i,cnt,tgt))
        return [b.name for b in bones],spec,bases,iks,world

    def ik_target_position(self,world,location):
        # An unparented empty's world translation is its location; IK solves in armature space.
        if all(abs(world[i][j]-(i==j))==0 for i in range(4) for j in range(4)):return list(location)
        return list(world.inverted() @ Vector(location))

    def evaluated_pose(self):
        if self.__dict__.get('_pose_inputs')!=self.pose_key():raise Unsupported('pose bone matrix read without a depsgraph update')
        names,spec,bases,iks,world=self.pose_spec()
        pose=_ik_pose_cached(spec,bases,[(i,c,self.ik_target_position(world,t.location)) for i,c,t in iks])
        return dict(zip(names,pose))

    def parent_world_matrix(self,use_evaluated=False,seen=None):
        if self.parent is None:return None
        pm=self.parent.matrix_world if use_evaluated else self.parent.world_matrix(seen)
        if self.parent_type=='BONE':
            if self.parent.type!='ARMATURE' or not self.parent_bone:raise Unsupported('BONE parent requires armature and parent_bone')
            bone=self.parent.data.bones[self.parent_bone]
            pm=pm @ bone.matrix_local @ Matrix.Translation((0.,bone.length,0.))
        elif self.parent_type!='OBJECT':raise Unsupported(f'parent_type {self.parent_type}')
        return pm

    def __setattr__(self,key,value):
        if key=='data':
            if self.type!='MESH' or not isinstance(value,Mesh):raise Unsupported('unsupported object data reassignment')
            self.data.users-=1;value.users+=1
        if key=='parent_type':
            if value not in ('OBJECT','BONE'):raise Unsupported(f'parent_type {value}')
        if key=='rotation_mode':
            if value not in ('XYZ','QUATERNION') or (value!=self.rotation_mode and self.tracks): raise Unsupported('rotation mode or changing animated rotation mode')
            if value!=self.rotation_mode:
                if value=='XYZ': self.rotation_euler=self.rotation_quaternion.to_euler()
                else:self.rotation_quaternion=self.rotation_euler.to_quaternion()
        if key=='matrix_basis':
            if self.tracks: raise Unsupported('animated matrix_basis assignment')
            self.location,euler,self.scale=decompose_trs(Matrix(value))
            if self.rotation_mode=='QUATERNION':self.rotation_quaternion=euler.to_quaternion()
            else:self.rotation_euler=euler
            return
        if key=='matrix_world':
            if self.tracks: raise Unsupported('animated matrix assignment')
            m=Matrix(value)
            if self.parent is not None:m=(self.parent_world_matrix(use_evaluated=True) @ self.matrix_parent_inverse).inverted() @ m
            self.location,euler,self.scale=decompose_trs(m)
            if self.rotation_mode=='QUATERNION':self.rotation_quaternion=euler.to_quaternion()
            else:self.rotation_euler=euler
            self.evaluated_world=Matrix(value)
            return
        if key=='matrix_parent_inverse': value=Matrix(value)
        super().__setattr__(key,value)

    @property
    def matrix_basis(self):return self.local_matrix()

    def euler(self):
        return self.rotation_quaternion.to_euler() if self.rotation_mode=='QUATERNION' else self.rotation_euler

    def local_matrix(self):return matrix_trs(self.location,self.euler(),self.scale)

    def world_matrix(self,seen=None):
        seen=set() if seen is None else seen
        if id(self) in seen:raise Unsupported('cyclic object parenting')
        seen.add(id(self))
        m=self.local_matrix()
        if self.parent is not None: m=self.parent_world_matrix(use_evaluated=False,seen=seen) @ self.matrix_parent_inverse @ m
        if self.constraints:
            if self.type not in ('CAMERA','LIGHT') or len(self.constraints)!=1 or (self.type=='LIGHT' and self.parent is not None):raise Unsupported('only single camera/light TRACK_TO is native')
            c=self.constraints[0]
            if c.mute or c.target is None:return m
            target=c.target
            if not isinstance(target,Object) or target is self or target.parent is not None or target.tracks or target.constraints:
                raise Unsupported('TRACK_TO requires unparented static target')
            if (c.track_axis,c.up_axis,c.use_target_z,c.influence,c.owner_space,c.target_space)!=('TRACK_NEGATIVE_Z','UP_Y',False,1.,'WORLD','WORLD'):
                raise Unsupported('unmapped TRACK_TO constraint parameters')
            world_pos,_,world_scale=decompose_trs(m)
            direction=target.location-world_pos
            if direction.length<1e-8 or direction.normalized().cross(Vector((0,0,1))).length<1e-8:raise Unsupported('degenerate TRACK_TO direction')
            m=Matrix.Translation(world_pos) @ direction.to_track_quat('-Z','Y').to_matrix().to_4x4() @ Matrix.Diagonal((*world_scale,1))
        return m

    @property
    def matrix_world(self):return self.evaluated_world.copy()

    def evaluated_get(self,depsgraph):
        if isinstance(depsgraph,Depsgraph) and self.type=='ARMATURE' and self.linked:
            # Evaluated armature: read-only pose bones answering the evaluated (IK) pose.
            bones=Registry(None)
            bones.extend(EvaluatedPoseBone(pb,bones) for pb in self.pose.bones)
            return EvaluatedObject(name=self.name,type='ARMATURE',data=self.data,pose=Record(bones=bones),matrix_world=self.matrix_world)
        if not isinstance(depsgraph,Depsgraph) or self.type!='MESH' or self.tracks or self.parent is not None:raise Unsupported('evaluated mesh requires a static unparented mesh')
        return depsgraph.snapshot(self)

    def convert_space(self,pose_bone=None,matrix=None,from_space='WORLD',to_space='WORLD'):
        # Pose space -> the bone's LOCAL (basis) space for default bone inheritance: the inverse of
        # parent pose @ rest offset (or of the rest matrix for a root bone), times the matrix.
        if self.type!='ARMATURE' or not isinstance(pose_bone,PoseBone) or pose_bone._owner is not self or (from_space,to_space)!=('POSE','LOCAL') or matrix is None:raise Unsupported('Object.convert_space')
        m=Matrix(matrix)
        if len(m)!=4:raise Unsupported('Object.convert_space')
        b=pose_bone.bone;p=pose_bone.parent
        base=b.matrix_local if p is None else p.matrix @ (p.bone.matrix_local.inverted() @ b.matrix_local)
        return base.inverted() @ m

    def select_set(self,state): self.selected=state
    def keyframe_insert(self,data_path,frame,index=-1):
        if self.type=='CAMERA':
            if data_path not in ('location','rotation_euler','rotation_quaternion') or index!=-1:raise Unsupported('camera keyframe channel')
            if data_path=='rotation_quaternion' and self.rotation_mode!='QUATERNION':raise Unsupported('quaternion keyframes on non-quaternion rotation')
        elif self.type not in ('MESH','EMPTY') or data_path not in ('location','rotation_euler','scale') or index not in (-1,0,1,2):raise Unsupported('keyframe channel')
        if data_path=='rotation_euler' and self.rotation_mode!='XYZ':raise Unsupported('Euler keyframes on non-Euler rotation')
        # A single scalar curve is equivalent to a vector curve only if the
        # unkeyed components remain constant. Validate at serialization below.
        return self._insert_key(data_path,frame,index,list(getattr(self,data_path)))

    def evaluate_frame(self,frame):
        views=self.__dict__.get('_curve_views',{})
        for channel,points in self.tracks.items():
            idx=next(iter(points.values())).index
            v=_sample_keys(points,frame,channel not in views or views[channel].extrapolation=='CONSTANT')
            if idx==-1:setattr(self,channel,v)
            else:getattr(self,channel)[idx]=v[idx]
        if self.type=='ARMATURE':
            for pb in self.pose.bones:
                for channel,points in pb._tracks.items():setattr(pb,channel,_sample_keys(points,frame,False))


class BMVert(Record):
    def __init__(self,co,index):
        super().__init__(co=Vector(co),index=index)


class BMEdge(Record):
    def __init__(self,verts,index,owner):
        super().__init__(verts=list(verts),index=index,smooth=True,owner=owner,linked=[])

    @property
    def link_faces(self):
        return self.linked

    @property
    def is_boundary(self): return len(self.link_faces)==1

    @property
    def is_manifold(self): return len(self.link_faces)==2

    def calc_face_angle(self,fallback=None):
        fs=self.link_faces
        if len(fs)!=2:
            if fallback is not None:return fallback
            raise Unsupported('face angle of non-manifold edge')
        return fs[0].normal.angle(fs[1].normal)


class BMFace(Record):
    def __init__(self,verts,index):
        super().__init__(verts=list(verts),smooth=False,index=index)

    @property
    def normal(self): return face_normal([v.co for v in self.verts])

    def normal_flip(self):self.verts.reverse()


class BMVertices(list):
    def new(self,co):
        v=BMVert(co,len(self));self.append(v);return v
    def ensure_lookup_table(self):pass
    def index_update(self):
        for i,v in enumerate(self):v.index=i


class BMFaces(list):
    def __init__(self,owner):super().__init__();self.owner=owner
    def new(self,verts):
        verts=list(verts)
        if len(verts)<3 or len({id(v) for v in verts})!=len(verts):raise Unsupported('degenerate BMesh face')
        if any(v.index>=len(self.owner.verts) or self.owner.verts[v.index] is not v for v in verts):raise Unsupported('foreign BMesh vertex')
        f=BMFace(verts,len(self));self.append(f)
        for a,b in zip(verts,verts[1:]+verts[:1]):self.owner.edges._ensure(a,b).linked.append(f)
        return f
    def ensure_lookup_table(self):pass
    def index_update(self):
        for i,f in enumerate(self):f.index=i


class BMEdges(list):
    def __init__(self,owner):super().__init__();self.owner=owner;self.by_pair={}
    def _ensure(self,a,b):
        key=frozenset((id(a),id(b)))
        e=self.by_pair.get(key)
        if e is None:e=BMEdge((a,b),len(self),self.owner);self.by_pair[key]=e;self.append(e)
        return e
    def new(self,verts):
        a,b=verts
        if a is b or a not in self.owner.verts or b not in self.owner.verts:raise Unsupported('invalid BMesh edge')
        if self.get((a,b)) is not None:raise Unsupported('duplicate BMesh edge')
        return self._ensure(a,b)
    def get(self,verts):return self.by_pair.get(frozenset(id(v) for v in verts))
    def ensure_lookup_table(self):pass
    def index_update(self):
        for i,e in enumerate(self):e.index=i


class BMesh:
    def __setattr__(self,key,value):
        if key not in ('verts','edges','faces','operations','_bevel_snapshot'):raise Unsupported(f'BMesh.{key}')
        object.__setattr__(self,key,value)
    def __getattribute__(self,key):
        if key in ('verts','edges','faces') and self.__dict__.get('operations'):
            raise Unsupported('BMesh topology access after deferred bevel')
        return object.__getattribute__(self,key)
    def __init__(self):self.verts=BMVertices();self.edges=BMEdges(self);self.faces=BMFaces(self);self.operations=[]
    def check_mutable(self):
        if self.operations:raise Unsupported('BMesh edit after deferred topology-changing operation')
    def from_mesh(self,m):
        self.check_mutable()
        if self.verts or self.faces:raise Unsupported('BMesh.from_mesh into non-empty mesh')
        v,f=m.polygon_geometry();verts=[self.verts.new(p) for p in v]
        flags=[p.use_smooth for p in m.polygon_flags] if m.polygon_flags is not None else [m.smooth]*len(f)
        for face,smooth in zip(f,flags):
            self.faces.new([verts[i] for i in face]).smooth=smooth
        for a,b in m.sharp_edges:
            e=self.edges.get((verts[a],verts[b]))
            if e is not None:e.smooth=False
    def to_mesh(self,m):
        verts,faces,edges=(object.__getattribute__(self,k) for k in ('verts','faces','edges'))
        verts.index_update()
        if self.operations:
            before,old_faces,old_edges=self._bevel_snapshot
            if old_faces!=[tuple(f.verts) for f in faces] or old_edges!=[tuple(e.verts) for e in edges] or len(before)!=len(verts):raise Unsupported('BMesh topology edit after deferred bevel')
            delta=verts[0].co-before[0]
            if any((v.co-b-delta).length>1e-9 for v,b in zip(verts,before)):raise Unsupported('nonuniform edit after deferred bevel')
            if any(not e.smooth for e in edges) or len({f.smooth for f in faces})>1:raise Unsupported('per-face or edge edit after deferred bevel')
        if any(not e.link_faces for e in edges):raise Unsupported('loose edges in BMesh output')
        m.from_pydata([v.co for v in verts],[],[[v.index for v in f.verts] for f in faces])
        flags={f.smooth for f in faces}
        if len(flags)>1:
            for p,f in zip(m.polygons,faces):p.use_smooth=f.smooth
        else:m.smooth=next(iter(flags),False)
        m.sharp_edges=[tuple(v.index for v in e.verts) for e in edges if not e.smooth]
        m.operations=list(self.operations)
    def free(self):pass
    def normal_update(self):pass


def recalc_face_normals(bm,faces):
    # Deferred native bevel preserves outward winding and computes its own normals.
    if bm.operations:
        if len(faces)==len(bm.faces) and all(op['type']=='BEVEL' for op in bm.operations):return {}
        raise Unsupported('normal recalculation after topology change')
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
    bm.check_mutable()
    for v in verts: v.co=v.co+vec
    return {}


def bmesh_scale(bm,verts,vec):
    bm.check_mutable()
    for v in verts: v.co=Vector(a*b for a,b in zip(v.co,vec))
    return {}


def bmesh_primitive(bm,verts,faces,matrix=None):
    bm.check_mutable()
    matrix=Matrix.Identity(4) if matrix is None else Matrix(matrix).to_4x4()
    out=[bm.verts.new(matrix @ p) for p in verts]
    for f in faces:bm.faces.new([out[i] for i in f])
    return {'verts':out}


def bmesh_cube(bm,size=2,matrix=None,calc_uvs=False):
    if calc_uvs:raise Unsupported('BMesh cube UV generation')
    return bmesh_primitive(bm,*primitive_polys('cube',[size]),matrix)


def bmesh_cone(bm,cap_ends=False,cap_tris=False,segments=32,radius1=1.,radius2=1.,depth=2.,matrix=None,calc_uvs=False):
    if calc_uvs:raise Unsupported('BMesh cone UV generation')
    return bmesh_primitive(bm,*cone_polys(radius1,radius2,depth,segments,cap_ends,cap_tris),matrix)


def bmesh_transform(bm,verts,matrix):
    bm.check_mutable();m=Matrix(matrix).to_4x4()
    for v in verts:v.co=m @ v.co
    return {}


def bmesh_extrude(bm,geom,use_keep_orig=False,**kwargs):
    bm.check_mutable()
    if kwargs or use_keep_orig or not geom or any(not isinstance(f,BMFace) for f in geom) or set(geom)!=set(bm.faces):raise Unsupported('extrusion requires full isolated face region')
    selected=set(geom);boundary=[]
    for f in geom:
        for a,b in zip(f.verts,f.verts[1:]+f.verts[:1]):
            e=bm.edges.get((a,b))
            if len(e.link_faces)==1:boundary.append((a,b))
            elif len(e.link_faces)!=2 or not all(g in selected for g in e.link_faces):raise Unsupported('nonmanifold extrusion region')
    if not boundary:raise Unsupported('extruding closed region')
    oldverts=list(bm.verts)
    if set(oldverts)!={v for f in geom for v in f.verts}:raise Unsupported('loose extrusion vertices')
    originals=list(geom); dup={v:bm.verts.new(v.co) for v in oldverts};result=list(dup.values())
    for f in originals:
        f2=bm.faces.new([dup[v] for v in reversed(f.verts)]);f2.smooth=f.smooth;result.append(f2)
    for a,b in boundary:result.append(bm.faces.new((b,a,dup[a],dup[b])))
    return {'geom':result}


def bmesh_remove_doubles(bm,verts,dist=1e-4):
    bm.check_mutable()
    if set(verts)!=set(bm.verts) or dist<0:raise Unsupported('partial/negative merge by distance')
    if dist==0:return {}
    oldfaces=[(f.verts[:],f.smooth) for f in bm.faces];oldedges=[(e.verts[:],e.smooth) for e in bm.edges]
    cell={}; remap={};new=[]
    for v in bm.verts:
        p=v.co; key=tuple(math.floor(x/dist) for x in p)
        candidates=[o for dx in (-1,0,1) for dy in (-1,0,1) for dz in (-1,0,1) for o in cell.get((key[0]+dx,key[1]+dy,key[2]+dz),[]) if (o.co-p).length<=dist]
        if candidates:remap[v]=min(candidates,key=lambda o:o.index)
        else:remap[v]=v;new.append(v);cell.setdefault(key,[]).append(v)
    bm.verts[:]=new;bm.verts.index_update();bm.edges=BMEdges(bm);bm.faces=BMFaces(bm);seen=set()
    for vs,smooth in oldfaces:
        vs=[remap[v] for v in vs];vs=[v for i,v in enumerate(vs) if v is not vs[i-1]]
        if len(vs)<3:continue
        if len(set(vs))!=len(vs):raise Unsupported('merge produced non-simple face')
        key=frozenset(vs)
        if key in seen:continue
        seen.add(key);bm.faces.new(vs).smooth=smooth
    for (a,b),smooth in oldedges:
        a,b=remap[a],remap[b]
        if a is not b and not smooth:bm.edges._ensure(a,b).smooth=False
    return {'targetmap':{v:w for v,w in remap.items() if v is not w}}


def bmesh_spin(bm,geom,cent,axis,angle,steps,use_merge=False,use_duplicate=False,**kwargs):
    bm.check_mutable()
    if bm.faces or kwargs or use_duplicate or not 1<=steps<=4096 or set(geom)!=set(bm.verts)|set(bm.edges):raise Unsupported('spin requires a full edge profile')
    if use_merge and abs(abs(angle)-2*math.pi)>1e-6:raise Unsupported('merged spin requires full revolution')
    axis=Vector(axis).normalized();cent=Vector(cent);orig=list(bm.verts);edges=[(e.verts[0],e.verts[1]) for e in bm.edges]
    if not axis.length or not edges or len(orig)*steps>1000000:raise Unsupported('invalid spin geometry')
    previous={v:v for v in orig}
    result=[]
    for k in range(1,steps+1):
        rot=Matrix.Rotation(angle*k/steps,3,axis); row={}
        for v in orig:
            if use_merge and k==steps:row[v]=v
            elif (v.co-cent).cross(axis).length<1e-10:row[v]=v
            else:row[v]=bm.verts.new(rot @ (v.co-cent)+cent);result.append(row[v])
        for a,b in edges:
            vs=[previous[a],previous[b],row[b],row[a]]; vs=[v for i,v in enumerate(vs) if v is not vs[i-1]]
            if len(vs)>=3:result.append(bm.faces.new(vs))
        previous=row
    return {'geom_last':list(previous.values())}


def bmesh_triangulate(bm,faces,quad_method='BEAUTY',ngon_method='BEAUTY'):
    bm.check_mutable()
    if set(faces)!=set(bm.faces) or quad_method!='SHORT_EDGE' or any(len(f.verts) not in (3,4) for f in faces):raise Unsupported('triangulate currently supports complete triangle/quad mesh with SHORT_EDGE')
    tris=[]
    for f in bm.faces:
        v=f.verts
        if len(v)==3:tris.append((v[:],f.smooth)); continue
        a,b,c,d=v
        if (a.co-c.co).length<=(b.co-d.co).length:tris.extend([((a,b,c),f.smooth),((a,c,d),f.smooth)])
        else:tris.extend([((a,b,d),f.smooth),((b,c,d),f.smooth)])
    sharp=[e.verts[:] for e in bm.edges if not e.smooth]
    bm.edges=BMEdges(bm);bm.faces=BMFaces(bm)
    for v,sm in tris:bm.faces.new(v).smooth=sm
    for a,b in sharp:bm.edges._ensure(a,b).smooth=False
    return {'faces':list(bm.faces)}


def bmesh_bevel(bm,geom,offset,segments=1,profile=.5,affect='EDGES',offset_type='OFFSET',clamp_overlap=False,**kwargs):
    bm.check_mutable()
    if kwargs or affect!='EDGES' or offset_type!='OFFSET' or profile!=.5 or offset<0 or not 1<=segments<=8:raise Unsupported('BMesh bevel options')
    if set(g for g in geom if isinstance(g,BMEdge))!=set(bm.edges):raise Unsupported('partial BMesh edge bevel')
    if len(bm.verts)!=8 or len(bm.faces)!=6 or any(len(f.verts)!=4 for f in bm.faces):raise Unsupported('BMesh bevel currently limited to full box edge selection')
    # The kernel's box bevel is restricted to an orthogonal axis-aligned box.
    for e in bm.edges:
        if sum(abs(x)>1e-9 for x in e.verts[1].co-e.verts[0].co)!=1:raise Unsupported('non-axis-aligned box bevel')
    # Full box edge bevel uses the same Rust kernel modifier as bpy bevel.
    # Width below half the smallest adjacent edge is non-clamping by construction.
    if offset*2>=min((e.verts[0].co-e.verts[1].co).length for e in bm.edges):raise Unsupported('overlap bevel')
    recalc_face_normals(bm,list(bm.faces))
    bm._bevel_snapshot=([v.co.copy() for v in bm.verts],[tuple(f.verts) for f in bm.faces],[tuple(e.verts) for e in bm.edges])
    bm.operations.append(dict(type='BEVEL',width=offset,segments=segments))
    # The result's new BMesh element references are not materialized before Rust evaluation.
    # Scripts requiring them must fall back, rather than receiving fabricated topology.
    return Record()


class CollectionObjects(list):
    """Objects directly in one collection (bpy_prop_collection with link/unlink)."""
    def __init__(self,owner,on_change):super().__init__();self.owner=owner;self.on_change=on_change
    def link(self,o):
        if not isinstance(o,Object):raise Unsupported('collection link of non-object')
        # Blender: RuntimeError "Object ... already in collection ..."
        if any(x is o for x in self):raise Unsupported('object already linked to collection')
        self.append(o);o.__dict__.setdefault('_collections',[]).append(self.owner);self.on_change(o)
    def unlink(self,o):
        if not any(x is o for x in self):raise Unsupported('object not in collection')
        self._drop(o);self.on_change(o)
    def _drop(self,o):
        self[:]=[x for x in self if x is not o]
        o.__dict__['_collections']=[c for c in o.__dict__.get('_collections',[]) if c is not self.owner]
    def get(self,name,default=None):return next((x for x in self if x.name==name),default)
    def __getitem__(self,key):
        if isinstance(key,str):
            found=self.get(key)
            if found is None:raise KeyError(f'bpy_prop_collection[key]: key "{key}" not found')
            return found
        return super().__getitem__(key)


class Collection(Record):
    def __init__(self,name,on_change):
        super().__init__(name=name,objects=None,children=[],hide_render=False,hide_viewport=False)
        self.__dict__['objects']=CollectionObjects(self,on_change)
    @property
    def all_objects(self):
        out=list(self.objects)
        for c in self.children:out.extend(o for o in c.all_objects if not any(o is x for x in out))
        return out


class LayerObjects(Record):
    """view_layer.objects: the active object plus iteration over objects in the scene."""
    def __init__(self,objects):
        super().__init__(active=None);self.__dict__['_objects']=objects
    def __iter__(self):return iter([o for o in self._objects if o.linked])
    def __len__(self):return sum(1 for o in self._objects if o.linked)
    def get(self,name,default=None):return next((o for o in self if o.name==name),default)


class World(Record):
    def __init__(self,name='World'):
        super().__init__(name=name,users=0,use_nodes=True,color=(.05,.05,.05),node_tree=NodeTree('Background',{'Color':(.05,.05,.05,1),'Strength':1.}))

    def __setattr__(self,key,value):
        # Blender 5.x worlds always render their node tree; use_nodes is a deprecated no-op.
        if key=='use_nodes':return
        super().__setattr__(key,value)


def capture(src):
    # Fallback before executing scripts importing modules beyond the native subset. Scripts are trusted
    # input, not a security boundary; exporting is deferred so failed attempts cannot leave half-built files.
    Registry.attempted_custom_nodes=False;Unsupported.raised=[]
    tree=ast.parse(src)
    modules=('bpy','math','mathutils','bmesh','bpy_extras','bpy_extras.anim_utils','os','os.path')
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(x.name not in modules for x in n.names): raise Unsupported('external import')
        if isinstance(n, ast.ImportFrom) and n.module not in modules: raise Unsupported(f'import {n.module}')
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='__import__' and len(n.args)==1 and not n.keywords and isinstance(n.args[0],ast.Constant) and n.args[0].value in modules:continue
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('open','exec','eval','__import__','compile','input'): raise Unsupported('external side effects')
    # Whole-mesh smooth/flat shading and uniform translation are independent of
    # tessellation. Lower only recognized loops whose loop variable is never read
    # elsewhere, so a deferred modifier does not fabricate Python topology.
    uniform={}
    for n in ast.walk(tree):
        if not isinstance(n,ast.For) or n.orelse or not isinstance(n.target,ast.Name) or not isinstance(n.iter,ast.Attribute) or len(n.body)!=1:continue
        a=n.body[0]
        if isinstance(a,ast.Assign) and len(a.targets)==1 and isinstance(a.value,ast.Constant) and type(a.value.value) is bool:
            t=a.targets[0]
            if isinstance(t,ast.Attribute) and (n.iter.attr,t.attr) in (('polygons','use_smooth'),('faces','smooth')) and isinstance(t.value,ast.Name) and t.value.id==n.target.id:
                uniform[id(n)]=(t.value,a.value,'__nb_uniform_smooth')
        if n.iter.attr=='verts' and isinstance(a,ast.AugAssign) and isinstance(a.op,ast.Add):
            t=a.target
            if isinstance(t,ast.Attribute) and t.attr in ('x','y','z') and isinstance(t.value,ast.Attribute) and t.value.attr=='co' and isinstance(t.value.value,ast.Name) and t.value.value.id==n.target.id:
                if all(isinstance(e,(ast.BinOp,ast.UnaryOp,ast.Constant,ast.Name,ast.Load,ast.operator,ast.unaryop)) and not (isinstance(e,ast.Name) and e.id==n.target.id) for e in ast.walk(a.value)):
                    uniform[id(n)]=(t.value.value,ast.Tuple([ast.Constant(t.attr),a.value],ast.Load()),'__nb_translate_axis')
    safe={id(v) for v,_,_ in uniform.values()}
    uses=[n for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and id(n) not in safe]
    nested_loads={n.id for scope in ast.walk(tree) if isinstance(scope,(ast.FunctionDef,ast.AsyncFunctionDef,ast.Lambda)) for n in ast.walk(scope) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and id(n) not in safe}
    top_level={id(n) for n in tree.body if isinstance(n,ast.For)}
    def loop_unused_after(n):
        if not any(v.id==n.target.id for v in uses):return True
        return id(n) in top_level and n.target.id not in nested_loads and not any(v.id==n.target.id and v.lineno>n.end_lineno for v in uses)
    class UniformOps(ast.NodeTransformer):
        def visit_For(self,n):
            if id(n) in uniform and loop_unused_after(n):
                _,value,helper=uniform[id(n)]
                return ast.copy_location(ast.Expr(ast.Call(ast.Name(helper,ast.Load()),[n.iter.value,value],[])),n)
            return self.generic_visit(n)
        def visit_Call(self,n):
            if ast.unparse(n.func)=='bmesh.ops.recalc_face_normals' and len(n.args)==1 and isinstance(n.args[0],ast.Name) and len(n.keywords)==1 and n.keywords[0].arg=='faces':
                expected=ast.unparse(n.args[0])+'.faces'
                actual=ast.unparse(n.keywords[0].value)
                if actual in (expected,expected+'[:]',f'list({expected})'):
                    return ast.copy_location(ast.Call(ast.Name('__nb_recalc_all',ast.Load()),n.args,[]),n)
            return self.generic_visit(n)
    tree=ast.fix_missing_locations(UniformOps().visit(tree))
    def uniform_smooth(mesh,state):
        if isinstance(mesh,Mesh):
            mesh.smooth=state
            if mesh.polygon_flags is not None:
                for p in mesh.polygon_flags:p.use_smooth=state
        elif isinstance(mesh,BMesh):
            for f in object.__getattribute__(mesh,'faces'):f.smooth=state
        else:raise Unsupported('uniform mesh smoothing')
    def translate_axis(bm,spec):
        if not isinstance(bm,BMesh):raise Unsupported('uniform BMesh translation')
        axis,amount=spec
        for v in object.__getattribute__(bm,'verts'):setattr(v.co,axis,getattr(v.co,axis)+amount)
    def recalc_all(bm):
        if not isinstance(bm,BMesh):raise Unsupported('BMesh normal recalculation')
        if not bm.operations:recalc_face_normals(bm,list(bm.faces))
        return {}
    data=Record(objects=Registry(Object),materials=Registry(Material),meshes=Registry(Mesh),armatures=Registry(Armature),actions=Registry(None),curves=Registry(Curve),worlds=Registry(World),
        cameras=Registry(lambda name:CameraData(name,scene)),
        lights=Registry(lambda name,type:Record(name=name,users=0,kind='LIGHT',type=type,energy=10.,color=(1,1,1),shape='DISK',size=.25,size_y=.25,shadow_soft_size=.1,spot_size=math.pi/4,spot_blend=.15,angle=math.radians(.526))))
    def relink(o):
        # In the scene iff some collection reachable from the scene collection holds it.
        o.linked=any(any(x is o for x in c.objects) for c in scene_collections())
    def scene_collections():
        out=[collection];i=0
        while i<len(out):out.extend(out[i].children);i+=1
        return out
    collection=Collection('Scene Collection',relink)
    id_registries=('objects','meshes','materials','armatures','curves','cameras','lights','actions','worlds')
    def on_remove(item):
        if not any(any(x is item for x in getattr(data,k)) for k in id_registries):return
        if isinstance(item,CameraData) and item.tracks:item._action.users-=1
        if any(c.tracks and c._action is item for c in data.cameras):raise Unsupported('removing a camera data action in use')
        # Blender's ID removal (do_unlink): objects using removed object data are
        # deleted with it; material slots referencing a removed material empty out.
        for o in list(data.objects):
            if o.type!='EMPTY' and o.data is item:data.objects.remove(o)
        if isinstance(item,Material):
            for m in list(data.meshes)+list(data.curves):m.materials[:]=[None if x is item else x for x in m.materials]
        if item is scene.world:scene.world=None
    Registry.on_remove=on_remove
    def batch_remove(ids):
        for item in list(ids):
            reg=next((getattr(data,k) for k in id_registries if any(x is item for x in getattr(data,k))),None)
            if reg is None:raise Unsupported('batch_remove of unknown datablock')
            reg.remove(item)
    data.__dict__['batch_remove']=batch_remove
    active_collection=[collection]
    def link(o):active_collection[0].objects.link(o)
    # Blender 5.3 factory settings render with EEVEE; only an explicit CYCLES
    # scene is rendered natively (glTF exports do not depend on the engine).
    render=Record(engine='BLENDER_EEVEE',resolution_x=1920,resolution_y=1080,resolution_percentage=100,fps=24,fps_base=1.,filepath='',film_transparent=False,image_settings=Record(file_format='PNG'))
    scene=Record(collection=collection,cursor=Record(location=Vector((0,0,0))),world=World(),camera=None,frame_start=1,frame_end=250,frame_current=1,render=render,cycles=Record(samples=32,use_denoising=True,device='CPU'),view_settings=Record(view_transform='AgX',look='None',exposure=0.,gamma=1.))
    def update_world():
        # bpy's RNA matrix_world is the last evaluated dependency-graph
        # transform, not live TRS. Explicit view_layer.update and operators
        # synchronise it; custom mesh linking and property writes do not.
        for o in data.objects:
            if o.linked:o.evaluated_world=o.world_matrix()
            # The pose (FK + IK) is evaluated from these inputs when a pose bone is read.
            if o.type=='ARMATURE':o.__dict__['_pose_inputs']=o.pose_key() if o.linked else None
    def frame_set(frame,subframe=0.):
        if subframe!=0. or frame!=int(frame) or frame<0:raise Unsupported('noninteger or negative scene frame')
        scene.frame_current=int(frame)
        for o in data.objects:o.evaluate_frame(frame)
        for c in {o.data for o in data.objects if o.linked and o.type=='CAMERA'}:c.evaluate_frame(frame)
        update_world()
    scene.__dict__['frame_set']=frame_set
    active=LayerObjects(data.objects)
    class Context(Record):
        def evaluated_depsgraph_get(self):
            update_world()
            return Depsgraph(snapshot=evaluated_snapshot)
        @contextlib.contextmanager
        def temp_override(self,object=None,active_object=None):
            if object is not active_object or object is None or object not in data.objects or not object.linked:raise Unsupported('unsupported context override')
            previous=active.active;active.active=object
            try:yield self
            finally:active.active=previous
        @property
        def active_object(self): return active.active
        @property
        def object(self): return active.active
        @property
        def selected_objects(self): return [o for o in data.objects if o.selected]
    Object.keyframe_interpolation=Record(keyframe_new_interpolation_type='BEZIER')
    Object.action_registry=data.actions
    Context.collection=property(lambda self:active_collection[0])
    context=Context(scene=scene,preferences=Record(edit=Object.keyframe_interpolation),view_layer=Record(objects=active,update=update_world))
    def factory_scene():
        # Blender 5.3 factory startup (verified by dumping it): "Collection" holds the
        # 2 m Cube (material "Material"), Camera and point Light; Cube selected/active.
        child=Collection('Collection',relink);collection.children.append(child);active_collection[0]=child
        data.materials.new('Dots Stroke');mat=data.materials.new('Material')
        mesh=data.meshes.new('Cube')
        mesh.from_pydata([(1,1,1),(1,1,-1),(1,-1,1),(1,-1,-1),(-1,1,1),(-1,1,-1),(-1,-1,1),(-1,-1,-1)],[],
                         [(0,4,6,2),(3,2,6,7),(7,6,4,5),(5,1,3,7),(1,0,2,3),(5,4,0,1)])
        mesh.materials.append(mat)
        cube=data.objects.new('Cube',mesh);child.objects.link(cube);cube.selected=True;active.active=cube
        cam_data=data.cameras.new('Camera');cam_data.clip_end=100.
        cam=data.objects.new('Camera',cam_data);cam.location=(7.358891487121582,-6.925790786743164,4.958309173583984)
        cam.rotation_euler=(1.1093189716339111,0.,0.8149281740188599);child.objects.link(cam);scene.camera=cam
        light_data=data.lights.new('Light','POINT');light_data.energy=1000.;light_data.shadow_soft_size=.1
        light=data.objects.new('Light',light_data);light.location=(4.076245307922363,1.0054539442062378,5.903861999511719)
        light.rotation_euler=(0.6503279805183411,0.055217113345861435,1.8663908243179321);child.objects.link(light)
        scene.world=data.worlds.new('World')
        scene.world.node_tree.nodes[0].inputs['Color'].default_value=(0.05087608844041824,)*3+(1.,)
        update_world()
    mode_state=['OBJECT']
    def reset(use_empty=False):
        for k in ('objects','meshes','armatures','materials','lights','cameras','actions','curves','worlds'): getattr(data,k).clear()
        collection.objects.clear();collection.children.clear();active_collection[0]=collection
        data.worlds.clear()
        # use_empty keeps only scenes/windows/workspaces: scene.world is None.
        active.active=None; scene.camera=None; scene.world=None; scene.cursor.location=(0,0,0); mode_state[0]='OBJECT'
        if not use_empty:factory_scene()
    factory_scene()
    def mode_set(mode='OBJECT'):
        if mode not in ('OBJECT','EDIT','POSE'):raise Unsupported(f'mode_set {mode}')
        if mode_state[0]=='EDIT' and mode!='EDIT':
            for a in data.armatures:a.sync_bones()
            for o in data.objects:
                if o.type=='ARMATURE':o.sync_pose()
        if mode in ('EDIT','POSE'):
            if active.active is None or active.active.type!='ARMATURE':raise Unsupported(f'{mode} mode requires active armature')
            if mode=='POSE':active.active.sync_pose()
        mode_state[0]=mode
        update_world()
        return {'FINISHED'}
    def pose_select_all(action='SELECT'):
        if mode_state[0]!='POSE' or action not in ('SELECT','DESELECT'):raise Unsupported('pose.select_all outside POSE mode')
        return {'FINISHED'}
    def select_all(action='SELECT'):
        if action not in ('SELECT','DESELECT'): raise Unsupported('selection action')
        for o in data.objects: o.selected=action=='SELECT'
        update_world()
    def delete(use_global=False,confirm=True):
        for o in list(data.objects):
            if o.selected: data.objects.remove(o)
        active.active=None
    def add(kind,params,location,rotation,scale):
        select_all('DESELECT'); m=data.meshes.new(kind.title(),primitive=[kind,params]); o=data.objects.new(kind.title(),m)
        link(o); o.selected=True; o.location=scene.cursor.location if location is None else location; o.rotation_euler=rotation; o.scale=scale; active.active=o
        update_world()
        return {'FINISHED'}
    def cube(size=2.,location=None,rotation=(0,0,0),scale=(1,1,1)):
        return add('cube',[size],location,rotation,scale)
    def cylinder(vertices=32,radius=1.,depth=2.,end_fill_type='NGON',location=None,rotation=(0,0,0),scale=(1,1,1)):
        if end_fill_type!='NGON': raise Unsupported('cylinder cap')
        return add('cylinder',[radius,depth,vertices],location,rotation,scale)
    def cone(vertices=32,radius1=1.,radius2=0.,depth=2.,end_fill_type='NGON',location=None,rotation=(0,0,0),scale=(1,1,1)):
        if end_fill_type!='NGON': raise Unsupported('cone cap')
        return add('cone',[radius1,radius2,depth,vertices],location,rotation,scale)
    def sphere(segments=32,ring_count=16,radius=1.,location=None,rotation=(0,0,0),scale=(1,1,1)):
        return add('sphere',[radius,segments,ring_count],location,rotation,scale)
    def torus(major_segments=48,minor_segments=12,major_radius=1.,minor_radius=.25,location=None,rotation=(0,0,0),scale=(1,1,1)):
        return add('torus',[major_radius,minor_radius,major_segments,minor_segments],location,rotation,scale)
    def plane(size=2.,location=None,rotation=(0,0,0),scale=(1,1,1)):
        return add('plane',[size],location,rotation,scale)
    def special(kind,location=None,rotation=(0,0,0),type='POINT'):
        select_all('DESELECT'); d=data.cameras.new('Camera') if kind=='CAMERA' else data.lights.new('Light',type)
        o=data.objects.new(d.name,d); o.location=scene.cursor.location if location is None else location; o.rotation_euler=rotation; link(o); o.selected=True; active.active=o
        if kind=='CAMERA' and scene.camera is None: scene.camera=o
        update_world()
    def empty_add(type='PLAIN_AXES',radius=1.,location=None,rotation=(0,0,0)):
        if type not in ('PLAIN_AXES','ARROWS','SINGLE_ARROW','CIRCLE','CUBE','SPHERE','CONE'):raise Unsupported('empty display type')
        select_all('DESELECT'); o=data.objects.new('Empty',None); link(o)
        o.location=scene.cursor.location if location is None else location; o.rotation_euler=rotation
        o.empty_display_type=type; o.empty_display_size=radius; o.selected=True; active.active=o;update_world()
        return {'FINISHED'}
    def convert(target='MESH'):
        if target!='MESH':raise Unsupported('curve conversion target')
        selected=context.selected_objects
        if not selected or any(o.type!='CURVE' or o.parent is not None or o.tracks or o.modifiers or o.data.users!=1 for o in selected):
            raise Unsupported('convert requires static selected single-user curves')
        for o in selected:
            old=o.data;verts,faces,smooth=old.mesh_geometry()
            mesh=data.meshes.new(old.name);mesh.from_pydata(verts,[],faces);mesh.smooth=smooth;mesh.materials=list(old.materials)
            old.users-=1;mesh.users+=1;o.__dict__['data']=mesh;o.type='MESH'
        update_world()
        return {'FINISHED'}
    def origin_set(type='GEOMETRY_ORIGIN',center='MEDIAN'):
        if type!='ORIGIN_CURSOR' or center!='MEDIAN':raise Unsupported('only ORIGIN_CURSOR is native')
        update_world()
        for o in context.selected_objects:
            if o.type!='MESH' or o.parent is not None or o.tracks or o.modifiers or o.data.users!=1 or any(x.parent is o for x in data.objects):
                raise Unsupported('origin_set requires static unparented single-user mesh without modifiers or dependent children')
            old=o.matrix_world
            o.location=scene.cursor.location
            delta=o.local_matrix().inverted() @ old
            o.data.transform(delta)
        update_world()
        return {'FINISHED'}
    def apply_transform(location=True,rotation=True,scale=True):
        for o in context.selected_objects:
            if o.type!='MESH' or o.parent is not None or o.tracks: raise Unsupported('transform_apply animated, parented or non-mesh')
            if (location and not rotation and any(o.euler())) or (rotation and not scale and list(o.scale)!=[1,1,1]): raise Unsupported('partial noncommuting transform')
            o.data.operations.append(dict(type='TRANSFORM',location=o.location.copy() if location else [0]*3,rotation=o.euler().copy() if rotation else [0]*3,scale=o.scale.copy() if scale else [1]*3))
            if location: o.location=(0,0,0)
            if rotation: o.rotation_euler=(0,0,0); o.rotation_quaternion=(1,0,0,0)
            if scale: o.scale=(1,1,1)
        update_world()
    def apply_modifier(modifier):
        o=active.active
        if not o or o.type!='MESH': raise Unsupported('modifier active mesh')
        m=o.modifiers[modifier]
        if m is not o.modifiers[0]: raise Unsupported('out-of-order modifier application')
        o.data.operations.append(json.loads(json.dumps(dump_modifier(o,m,set()))))
        if m.type=='BOOLEAN':o.data.materials[:]=merge_slots(o.data.materials,evaluated_slots(m.object))
        o.modifiers.remove(m)
        update_world()
    def merge_slots(target,operand):
        # Blender's EXACT/MANIFOLD Boolean result keeps every face's material
        # index but appends the operand's slots; an object without slots
        # contributes one empty slot (verified against Blender 5.3).
        out=list(target) or [None]
        for x in (list(operand) or [None]):
            if not any(x is y for y in out):out.append(x)
        return out
    def evaluated_slots(o,seen=frozenset()):
        if id(o) in seen:raise Unsupported('cyclic boolean modifier')
        slots=list(o.data.materials)
        for m in o.modifiers:
            if m.type=='BOOLEAN' and isinstance(m.object,Object) and m.object.type=='MESH':slots=merge_slots(slots,evaluated_slots(m.object,seen|{id(o)}))
        return slots
    def dump_modifier(o,m,stack):
        if m.type=='BEVEL' and m.__dict__.get('_clamp_explicit'):
            v,f=o.data.polygon_geometry()
            if len(v)!=8 or len(f)!=6 or any(len(face)!=4 for face in f):raise Unsupported('explicit bevel clamp on non-box')
            for face in f:
                for a,b in zip(face,face[1:]+face[:1]):
                    if sum(abs(x)>1e-9 for x in v[a]-v[b])!=1 or m.width*2>=(v[a]-v[b]).length:raise Unsupported('bevel clamp can change geometry')
        if m.type!='BOOLEAN': return m.dump()
        if m.solver not in ('EXACT','MANIFOLD') or m.operand_type!='OBJECT' or m.use_self or m.use_hole_tolerant: raise Unsupported('boolean solver/options')
        tool=m.object
        if not isinstance(tool,Object) or tool.type!='MESH' or tool is o or tool.parent is not None or o.parent is not None or tool.tracks or o.tracks: raise Unsupported('animated, parented or invalid boolean operand')
        return dict(type='BOOLEAN',operation=m.operation,tool=geometry(tool,stack),
                    tool_transform=dict(location=tool.location.copy(),rotation=tool.euler().copy(),scale=tool.scale.copy()),
                    target_transform=dict(location=o.location.copy(),rotation=o.euler().copy(),scale=o.scale.copy()))
    def geometry(o,stack,skip_armature=False):
        if id(o) in stack: raise Unsupported('cyclic boolean modifier')
        stack=stack|{id(o)}; m=o.data
        # Material/animation are object-level, not part of a CSG operand.
        flags=[p.use_smooth for p in m.polygon_flags] if m.polygon_flags is not None else []
        mixed=bool(flags) and len(set(flags))>1
        mods=[v for v in o.modifiers if not (skip_armature and v.type=='ARMATURE')]
        if any(v.type=='ARMATURE' for v in mods):raise Unsupported('unhandled ARMATURE modifier')
        ops=m.operations+[dump_modifier(o,v,stack) for v in mods]
        sharp=m.sharp_edges
        if o.__dict__.get('_auto_smooth') is not None:
            # Blender 5.x "Smooth by Angle" modifier: last in the stack, evaluated for
            # renders and export_apply=True; the default glTF export skips it.
            if len(stack)>1 or mods:raise Unsupported('Smooth by Angle modifier with other modifiers or as Boolean operand')
            if auto_smooth_mode[0]!='base':
                if mixed or sharp:sharp=sorted(set(map(tuple,sharp))|set(angle_sharp_edges(m,o.__dict__['_auto_smooth'])))
                else:
                    # Uniformly smooth faces: the kernel's split normals mark edges sharper
                    # than the angle, on the evaluated topology (e.g. after an applied bevel).
                    return dict(primitive=m.primitive,vertices=m._verts,faces=m.faces,smooth=True,smooth_angle=o.__dict__['_auto_smooth'],operations=ops)
        if mixed or sharp:
            if len(stack)>1 or any(op['type'] not in ('AFFINE','TRANSFORM') for op in ops):raise Unsupported('mixed smoothing with topology-changing operation')
            v,f=m.polygon_geometry()
            return dict(primitive=None,vertices=v,faces=f,smooth=True,face_smooth=flags or [m.smooth]*len(f),
                        sharp_edges=sharp,operations=[])
        return dict(primitive=m.primitive,vertices=m._verts,faces=m.faces,smooth=m.smoothing(),operations=ops)
    def evaluated_snapshot(o):
        g=json.loads(json.dumps(geometry(o,set()),allow_nan=False))
        return EvaluatedObject(name=o.name,geometry=g,materials=evaluated_slots(o))
    def new_from_object(evaluated,preserve_all_data_layers=False,depsgraph=None):
        if not isinstance(evaluated,EvaluatedObject) or preserve_all_data_layers or (depsgraph is not None and not isinstance(depsgraph,Depsgraph)):raise Unsupported('evaluated mesh options')
        g=evaluated.geometry;m=data.meshes.new(evaluated.name)
        m.primitive=g['primitive'];m._verts=[Vector(v) for v in g['vertices']];m.faces=g['faces'];m.smooth=g['smooth'];m.operations=g['operations']
        m.materials=list(evaluated.materials);m.sharp_edges=g.get('sharp_edges',[])
        if 'face_smooth' in g:
            for p,s in zip(m.polygons,g['face_smooth']):p.use_smooth=s
        return m
    data.meshes.new_from_object=new_from_object
    def join():
        update_world()
        target=active.active; selected=context.selected_objects
        if target not in selected or any(o.type!='MESH' or o.parent is not None or o.tracks or o.modifiers or o.data.users!=1 for o in selected):
            raise Unsupported('join requires selected static single-user meshes without modifiers')
        mats=target.data.materials
        if any(o.data.materials!=mats for o in selected):raise Unsupported('joining different material slots')
        if any(o.parent in selected for o in data.objects):raise Unsupported('join with dependent children')
        if any(o.data.sharp_edges or o.data.polygon_flags is not None or o.data.smoothing()!=target.data.smoothing() for o in selected):raise Unsupported('join with per-face smoothing')
        inverse=target.matrix_world.inverted()
        for o in selected:
            if o is target:continue
            target.data.operations.append(dict(type='MERGE',matrix=inverse @ o.matrix_world,geometry=geometry(o,set())))
            data.objects.remove(o)
        update_world()
        return {'FINISHED'}
    def shade_smooth(_auto=False):
        for o in context.selected_objects:
            if o.type=='MESH' and not _auto and o.__dict__.get('_auto_smooth') is not None:raise Unsupported('shade_smooth with Smooth by Angle modifier')
            if o.type=='MESH':
                o.data.smooth=True
                if o.data.polygon_flags is not None:
                    for p in o.data.polygon_flags: p.use_smooth=True
        update_world()
    def shade_by_angle(angle=math.pi/6,keep_sharp_edges=True):
        if not 0<=angle<=math.pi:raise Unsupported('invalid smooth angle')
        for o in context.selected_objects:
            if o.type!='MESH':raise Unsupported('angle smoothing nonmesh')
            if o.modifiers:raise Unsupported('angle smoothing after unapplied modifiers')
            m=o.data
            sharp=set(map(tuple,m.sharp_edges)) if keep_sharp_edges else set()
            m.sharp_edges=sorted(sharp|set(angle_sharp_edges(m,angle)))
            m.smooth=True
            for p in m.polygons:p.use_smooth=True
        update_world()
        return {'FINISHED'}
    def angle_sharp_edges(m,angle):
        v,faces=m.polygon_geometry()
        normals=[face_normal([v[i] for i in f]) for f in faces]
        edges={}
        for i,f in enumerate(faces):
            for a,b in zip(f,f[1:]+f[:1]):
                edges.setdefault(tuple(sorted((a,b))),[]).append(i)
        return [e for e,adj in edges.items() if len(adj)==2 and normals[adj[0]].angle(normals[adj[1]])>angle+1e-7]
    auto_smooth_mode=[None]
    def set_auto_smooth_mode(mode):
        if not any(o.__dict__.get('_auto_smooth') is not None for o in data.objects if o.linked):return
        if auto_smooth_mode[0] not in (None,mode):raise Unsupported('Smooth by Angle modifier both applied and unapplied in outputs')
        auto_smooth_mode[0]=mode
    def shade_auto_smooth(angle=math.pi/6):
        # Blender 5.x: faces become smooth and a "Smooth by Angle" NODES modifier is
        # added (repeated calls retune it). Renders and export_apply=True evaluate it;
        # the default glTF export writes the smooth base mesh. Resolved in geometry().
        if not 0<=angle<=math.pi:raise Unsupported('invalid smooth angle')
        for o in context.selected_objects:
            if o.type!='MESH':raise Unsupported('auto smooth nonmesh')
            if any(m.type!='ARMATURE' for m in o.modifiers):raise Unsupported('Smooth by Angle after other modifiers')
            o.__dict__['_auto_smooth']=angle
        shade_smooth(_auto=True)
        return {'FINISHED'}
    exports=[]; snapshots=[]
    def defer(flag,path):
        if any(e[0]==flag for e in exports): raise Unsupported('multiple exports of the same kind')
        update_world()
        snapshots.append(json.dumps(describe(),sort_keys=True,allow_nan=False))
        exports.append([flag,path]); return {'FINISHED'}
    def export(filepath,export_format='GLB',**kwargs):
        if export_format!='GLB' or any(k not in ('export_apply','export_animations','use_selection','export_frame_range','export_force_sampling','export_bake_animation','export_cameras','export_lights') for k in kwargs):raise Unsupported('glTF export options')
        if kwargs.get('export_lights',False) and any(o.data.type!='AREA' for o in data.objects if o.linked and o.type=='LIGHT'):
            raise Unsupported('punctual glTF lights require source unit conversion')
        # Blender glTF exports no area lights even with export_lights=True.
        if kwargs.get('use_selection',False) and any(not o.selected for o in data.objects if o.linked and o.type=='MESH'):raise Unsupported('selection-only export of partial scene')
        ik_target_ids={id(c.target) for o in data.objects if o.linked and o.type=='ARMATURE' for pb in o.pose.bones for c in pb.constraints if not c.mute and c.target is not None}
        if not kwargs.get('export_animations',True) and (any(o.tracks for o in data.objects) or ik_target_ids or any(c.tracks for c in data.cameras)):raise Unsupported('animation export disabled with animated scene')
        # An armature action is sampled with its constraints (IK) evaluated, like a baked export.
        sample_pose=any_pose_keyed()
        if sample_pose and not kwargs.get('export_force_sampling',True):raise Unsupported('unsampled glTF export of pose keyframes')
        # Blender's glTF default (export_apply=False) writes the *unmodified* mesh while
        # renders evaluate the stack; the native IR holds one evaluated mesh.
        if not kwargs.get('export_apply',False) and (reason:=unapplied_glb_reason()):raise Unsupported(reason)
        set_auto_smooth_mode('angle' if kwargs.get('export_apply',False) else 'base')
        # A baked export samples the IK-evaluated pose: the native solver is Blender's legacy
        # IK (R16 kernel ik.rs, <0.001 mm on every frame), so no fallback is needed.
        if 'export_force_sampling' in kwargs or 'export_frame_range' in kwargs:
            for o in data.objects:
                for channel,points in o.tracks.items():
                    frames=sorted(points)
                    is_ik_target=id(o) in ik_target_ids and channel=='location'
                    if is_ik_target:
                        if any(p.interpolation not in ('LINEAR','CONSTANT','BEZIER') for p in points.values()) or (len(points)>2 and any(p.interpolation=='BEZIER' for p in points.values())):
                            raise Unsupported('explicit sampling of multi-key nonlinear IK curve')
                    elif (channel=='rotation_euler' and o.type!='CAMERA') or any(p.interpolation!='LINEAR' for p in points.values()):
                        raise Unsupported('explicit sampling of nonlinear/rotation curves')
                    if kwargs.get('export_frame_range',False) and (frames[0]!=scene.frame_start or frames[-1]!=scene.frame_end):raise Unsupported('animation clip requires additional sampling')
                    if frames[0]!=scene.frame_start:raise Unsupported('animation first frame differs from scene start')
        include_cameras=bool(kwargs.get('export_cameras',False))
        if include_cameras and kwargs.get('use_selection',False) and any(not o.selected for o in data.objects if o.linked and o.type=='CAMERA'):
            raise Unsupported('selection-only export of partial camera set')
        if include_cameras and any(x['rolled'] for o in data.objects if o.linked and o.type=='CAMERA' for x in camera_samples(o)):
            raise Unsupported('glTF camera export of a rolling camera')
        if any(e[0]=='--out' and ('--include-cameras-glb' in e[2:])!=include_cameras for e in exports):raise Unsupported('mixed GLB camera export options')
        result=defer('--out',filepath)
        if include_cameras:exports[-1].append('--include-cameras-glb')
        # Blender's baked export samples the IK-evaluated pose into per-bone channels.
        if (kwargs.get('export_bake_animation',False) or sample_pose) and ik_target_ids:exports[-1].append('--glb-bake-ik')
        return result
    def ik_constraints():
        return [c for o in data.objects if o.linked and o.type=='ARMATURE' for pb in o.pose.bones for c in pb.constraints if not c.mute and c.target is not None]
    def pose_keyed(o):return o.type=='ARMATURE' and any(pb._tracks for pb in o.pose.bones)
    def any_pose_keyed():return any(pose_keyed(o) for o in data.objects if o.linked)
    def target_location_at(t,frame):
        loc=list(t.location);pts=t.tracks.get('location')
        if pts:
            views=t.__dict__.get('_curve_views',{})
            v=_sample_keys(pts,frame,'location' not in views or views['location'].extrapolation=='CONSTANT')
            idx=next(iter(pts.values())).index
            if idx==-1:loc=list(v)
            else:loc[idx]=v[idx]
        return loc
    def check_pose(o):
        # Native rigs carry no FK channels (IK from the rest pose, baked per frame). Pose bone keys
        # are native only if Blender's sampled export -- IK on top of the keyed pose at every frame --
        # equals that: e.g. scripts keying the IK solution they read back (manual IK bakes).
        if not pose_keyed(o):
            if any(not pb.at_rest() for pb in o.pose.bones):raise Unsupported('posed armature bones without keyframes')
            return
        names,spec,bases,iks,world=o.pose_spec()
        if not iks:raise Unsupported('pose bone keyframes without IK')
        pbs=list(o.pose.bones);rest=[[list(r) for r in _I3] for _ in pbs]
        frames=sorted({f for pb in pbs for pts in pb._tracks.values() for f in pts})
        if frames[0]!=scene.frame_start or frames[-1]!=scene.frame_end:raise Unsupported('pose keyframes not spanning the scene frame range')
        if any(not pb._tracks and bases[i]!=rest[i] for i,pb in enumerate(pbs)):raise Unsupported('static pose rotation alongside pose keyframes')
        worst=0.
        for f in sorted(set(range(scene.frame_start,scene.frame_end+1))|{scene.frame_current}):
            targets=[(i,c,o.ik_target_position(world,target_location_at(t,f))) for i,c,t in iks]
            keyed=[_quat_m3(_sample_keys(pb._tracks['rotation_quaternion'],f,False)) if pb._tracks else rest[i] for i,pb in enumerate(pbs)]
            for (F1,h1,t1),(F2,h2,t2) in zip(_ik_pose_cached(spec,rest,targets),_ik_pose_cached(spec,keyed,targets)):
                worst=max(worst,max(abs(a-b) for r1,r2 in zip(F1,F2) for a,b in zip(r1,r2)),max(abs(a-b) for a,b in zip(h1+t1,h2+t2)))
        if worst>1e-6:raise Unsupported('pose bone keyframes differ from the IK-evaluated pose')
    def unapplied_glb_reason():
        for o in data.objects:
            if not o.linked or o.type!='MESH':continue
            if any(m.type!='ARMATURE' for m in o.modifiers):return 'glTF export without export_apply keeps modifiers unapplied'
        return None
    def save(filepath):
        if any(o.__dict__.get('_auto_smooth') is not None for o in data.objects if o.linked):raise Unsupported('Smooth by Angle modifier in .blend')
        if any_pose_keyed():raise Unsupported('.blend export of pose bone keyframes')
        if any(x['rolled'] for o in data.objects if o.linked and o.type=='CAMERA' for x in camera_samples(o)):raise Unsupported('.blend export of a rolling camera')
        # The native .blend compiler rebuilds plain Principled materials only.
        if any(o.linked and o.type=='MESH' and o.data.materials and o.data.materials[0] is not None and len(o.data.materials[0].node_tree.links)>1 for o in data.objects):raise Unsupported('.blend export of a node-graph material')
        return defer('--blend',filepath)
    def render_still(write_still=False,animation=False):
        if not write_still or animation or not render.filepath or render.image_settings.file_format!='PNG': raise Unsupported('render mode')
        p=render.filepath if render.filepath.lower().endswith('.png') else render.filepath+'.png'
        if render.engine!='CYCLES':raise Unsupported('script render with a non-Cycles engine')
        set_auto_smooth_mode('angle')
        return defer('--pathtrace',p)
    bpy=types.ModuleType('bpy'); bpy.data=data; bpy.context=context
    bpy.ops=Record(mesh=Record(primitive_cube_add=cube,primitive_cylinder_add=cylinder,primitive_uv_sphere_add=sphere,primitive_cone_add=cone,primitive_torus_add=torus,primitive_plane_add=plane),
        object=Record(select_all=select_all,delete=delete,join=join,convert=convert,transform_apply=apply_transform,modifier_apply=apply_modifier,shade_smooth=shade_smooth,shade_auto_smooth=shade_auto_smooth,shade_smooth_by_angle=shade_by_angle,empty_add=empty_add,origin_set=origin_set,mode_set=mode_set,camera_add=lambda **kw:special('CAMERA',**kw),light_add=lambda **kw:special('LIGHT',**kw)),
        pose=Record(select_all=pose_select_all),
        wm=Record(read_factory_settings=reset,save_as_mainfile=save),export_scene=Record(gltf=export),render=Record(render=render_still))
    sys.modules['bpy']=bpy; mu=types.ModuleType('mathutils'); mu.Vector=Vector; mu.Euler=Euler; mu.Matrix=Matrix; mu.Quaternion=Quaternion; sys.modules['mathutils']=mu
    # Blender 4.4+ action slots: the common single-object channel bag accessor.
    # Reject unknown slots rather than inventing a curve.
    extras=types.ModuleType('bpy_extras'); extras.__path__=[]; anim=types.ModuleType('bpy_extras.anim_utils')
    def channelbag(action,slot):
        if slot is not action.slot: raise Unsupported('action slot')
        return Record(fcurves=action._fcurves)
    anim.action_get_channelbag_for_slot=channelbag; extras.anim_utils=anim
    sys.modules['bpy_extras']=extras; sys.modules['bpy_extras.anim_utils']=anim
    bm=types.ModuleType('bmesh'); bm.new=BMesh; bm.ops=Record(recalc_face_normals=recalc_face_normals,translate=bmesh_translate,scale=bmesh_scale,create_cube=bmesh_cube,create_cone=bmesh_cone,transform=bmesh_transform,extrude_face_region=bmesh_extrude,remove_doubles=bmesh_remove_doubles,spin=bmesh_spin,bevel=bmesh_bevel,triangulate=bmesh_triangulate)
    bm.types=Record(BMVert=BMVert,BMEdge=BMEdge,BMFace=BMFace); sys.modules['bmesh']=bm
    # Path assembly only; file writes remain deferred and other OS APIs are unsupported.
    safe_os=types.ModuleType('os'); safe_path=types.ModuleType('os.path'); safe_os.getcwd=os.getcwd
    safe_path.join=os.path.join; safe_os.path=safe_path
    sys.modules['os']=safe_os; sys.modules['os.path']=safe_path
    def camera_samples(o):
        chain=[o]; p=o.parent
        while p is not None:
            if p in chain or p.type!='EMPTY' or not p.linked or p.constraints:raise Unsupported('camera parent requires linked unconstrained empty hierarchy')
            chain.append(p);p=p.parent
        if not any(x.tracks for x in chain):return []
        if any(list(x.scale)!=[1,1,1] or 'scale' in x.tracks for x in chain):raise Unsupported('animated camera hierarchy scale')
        if scene.frame_end-scene.frame_start>10000:raise Unsupported('camera bake frame limit')
        saved=[(x,x.location.copy(),x.rotation_euler.copy(),x.rotation_quaternion.copy()) for x in chain]
        samples=[]
        try:
            for frame in range(scene.frame_start,scene.frame_end+1):
                for x in chain:x.evaluate_frame(frame)
                m=o.world_matrix(); pos,_,scale=decompose_trs(m)
                if any(abs(v-1)>1e-8 for v in scale):raise Unsupported('animated camera world scale')
                rotation=m.to_3x3()
                forward=rotation @ Vector((0,0,-1)); up=rotation @ Vector((0,1,0))
                right=forward.cross(Vector((0,0,1)))
                # World-up cameras keep the position/target form; rolled or pole-facing
                # poses also carry the sampled camera up vector.
                rolled=right.length<1e-8 or right.normalized().cross(forward).dot(up)<1-1e-8
                samples.append(dict(frame=frame,position=pos,target=pos+forward,up=up.normalized(),rolled=rolled))
        finally:
            for x,loc,rot,quat in saved:x.location,x.rotation_euler,x.rotation_quaternion=loc,rot,quat
        return samples
    def skin_binding(o,arm):
        verts=o.data.vertices
        bones={b.name:i for i,b in enumerate(arm.data.bones)}
        groups=[g for g in o.vertex_groups if g.name in bones]
        if not verts or not groups:raise Unsupported('no bone vertex weights')
        if len(groups)==1 and all(abs(groups[0].weights.get(v.index,0.)-1.)<1e-6 for v in verts):
            return dict(rig_id=arm.name,bone_name=groups[0].name),None
        if any(m.type!='ARMATURE' for m in o.modifiers):raise Unsupported('weighted skin topology modifiers')
        if o.data.primitive and o.data.primitive[0] not in ('cube','plane'):
            raise Unsupported('weighted skin primitive vertex order')
        if any(len(g.weights)>len(verts) or any(i<0 or i>=len(verts) for i in g.weights) for g in groups):raise Unsupported('invalid vertex group index')
        skin_joints=[];skin_weights=[]
        for v in verts:
            w=[(bones[g.name],g.weights.get(v.index,0.)) for g in groups if g.weights.get(v.index,0.)>0.]
            if not w or len(w)>4:raise Unsupported('skin requires 1 to 4 nonzero bone weights per vertex')
            total=sum(x[1] for x in w)
            skin_joints.append([x[0] for x in w]+[0]*(4-len(w)))
            skin_weights.append([x[1]/total for x in w]+[0.]*(4-len(w)))
        v,f=o.data.polygon_geometry();flags=[p.use_smooth for p in o.data.polygon_flags] if o.data.polygon_flags is not None else []
        geo=dict(primitive=None,vertices=v,faces=f,smooth=o.data.smoothing(),operations=[],skin_joints=skin_joints,skin_weights=skin_weights)
        if flags and len(set(flags))>1 or o.data.sharp_edges:
            geo.update(smooth=True,face_smooth=flags or [o.data.smooth]*len(f),sharp_edges=o.data.sharp_edges)
        return dict(rig_id=arm.name,bone_name=None),geo
    def describe():
        if mode_state[0]!='OBJECT':raise Unsupported('scene exported outside OBJECT mode')
        objects=[]; rigs=[]
        target_empties={id(c.target) for o in data.objects if o.linked and o.type in ('CAMERA','LIGHT') for c in o.constraints if c.target is not None and not c.mute}
        ik_target_empties=set()
        for o in data.objects:
            if not o.linked or o.type!='ARMATURE': continue
            if o.parent is not None or o.tracks or o.constraints or o.modifiers:raise Unsupported('parented/animated/constrained armature')
            if not o.data.bones:raise Unsupported('empty armature')
            o.sync_pose()
            check_pose(o)
            bone_names={b.name for b in o.data.bones}
            if len(bone_names)!=len(o.data.bones):raise Unsupported('duplicate bone names')
            by_name={b.name:b for b in o.data.bones}
            for b in o.data.bones:
                seen_b=set(); cur=b
                while cur is not None:
                    if cur.name in seen_b:raise Unsupported('cyclic bone hierarchy')
                    seen_b.add(cur.name); cur=cur.parent
            ik_tracks=[]
            for pb in o.pose.bones:
                for c in pb.constraints:
                    if c.mute or c.target is None:continue
                    if c.type!='IK' or c.subtarget or c.pole_target is not None or not c.use_tail or c.use_stretch or abs(c.influence-1.)>1e-6:
                        raise Unsupported('unmapped IK constraint options')
                    tgt=c.target
                    if not isinstance(tgt,Object) or tgt.type!='EMPTY' or not tgt.linked or tgt.parent is not None or tgt.constraints or any(x.parent is tgt for x in data.objects):
                        raise Unsupported('IK target requires unparented linked empty')
                    if any(ch!='location' for ch in tgt.tracks):raise Unsupported('IK target non-location track')
                    # Validate lock_ik_x/y/z: only allowed on bones outside the active IK chain
                    chain_names=[]; cur_pb=pb; cnt=int(c.chain_count)
                    while cur_pb is not None and (cnt==0 or len(chain_names)<cnt):
                        chain_names.append(cur_pb.name)
                        if cur_pb.lock_ik_x or cur_pb.lock_ik_y or cur_pb.lock_ik_z:
                            raise Unsupported('locked IK axis inside active IK chain')
                        cur_pb=cur_pb.parent
                    ik_target_empties.add(id(tgt))
                    if 'location' in tgt.tracks:
                        pts=tgt.tracks['location']
                        idx=next(iter(pts.values())).index
                        if idx!=-1 and any(any(v.value[i]!=tgt.location[i] for i in range(3) if i!=idx) for v in pts.values()):
                            raise Unsupported('changing unkeyed IK target components')
                        if len(pts)>2 and any(v.interpolation=='BEZIER' for v in pts.values()):
                            raise Unsupported('multi-key nonlinear IK target curve')
                        kfs=[dict(frame=f,value=list(v.value),interpolation=v.interpolation) for f,v in sorted(pts.items())]
                    else:
                        kfs=[dict(frame=float(scene.frame_start),value=list(tgt.location),interpolation='LINEAR')]
                    ik_tracks.append(dict(tip_bone=pb.name,chain_count=cnt,keyframes=kfs))
            rigs.append(dict(
                id=o.name,
                origin=dict(location=o.location,rotation=o.euler(),scale=o.scale),
                bones=[dict(name=b.name,parent=b.parent.name if b.parent is not None else None,head=list(b.head_local),tail=list(b.tail_local),roll_deg=math.degrees(b.roll)) for b in o.data.bones],
                ik_tracks=ik_tracks,
            ))
        for o in data.objects:
            if not o.linked: continue
            if o.type=='ARMATURE': continue
            if o.type not in ('MESH','EMPTY','CAMERA','LIGHT'):raise Unsupported('unconverted nonmesh datablock')
            if o.type=='EMPTY':
                if o.constraints:raise Unsupported('constraints on empty')
                if any(x.parent is o and x.type not in ('MESH','EMPTY','CAMERA') for x in data.objects):raise Unsupported('noncamera parenting requires pose baking')
                if id(o) in target_empties:
                    if o.tracks or o.parent is not None or any(x.parent is o for x in data.objects):raise Unsupported('animated/parented TRACK_TO target')
                    continue # keep the prior baked static camera target representation
                # IK targets stay ordinary (animated) empties: Blender's glTF exports their
                # action; the rig's ik_tracks copy the same keys for native solving.
            for fc in o.__dict__.get('_curve_views',{}).values():
                if fc.extrapolation=='CONSTANT':continue
                if fc.extrapolation!='LINEAR' or not fc.points or min(fc.points)>scene.frame_start or max(fc.points)<scene.frame_end:
                    raise Unsupported('nonconstant FCurve extrapolation outside keyed timeline')
            location,rotation,scale=o.location,o.euler(),o.scale
            parent_name=None
            rig_attach=None
            skip_armature=False
            skin_geometry=None
            if o.constraints:
                if any(c.target is None or not c.target.linked for c in o.constraints):raise Unsupported('unlinked TRACK_TO target')
                location,rotation,scale=decompose_trs(o.world_matrix())
            if o.parent is not None and o.type=='CAMERA':
                if o.parent.type!='EMPTY' or not o.parent.linked:raise Unsupported('camera parent requires linked empty')
                location,rotation,scale=decompose_trs(o.world_matrix())
            elif o.parent is not None and o.parent.type=='ARMATURE':
                if o.type!='MESH' or o.tracks or o.constraints or not o.parent.linked:
                    raise Unsupported('armature child requires static linked mesh')
                arm=o.parent
                if o.parent_type=='BONE':
                    if not o.parent_bone or arm.data.bones.get(o.parent_bone) is None:raise Unsupported('invalid parent_bone')
                    location,rotation,scale=decompose_trs(o.world_matrix())
                    rig_attach=dict(rig_id=arm.name,bone_name=o.parent_bone)
                elif o.parent_type=='OBJECT':
                    arm_mods=[m for m in o.modifiers if m.type=='ARMATURE']
                    if len(arm_mods)!=1 or arm_mods[0].object is not arm or not arm_mods[0].use_vertex_groups or arm_mods[0].use_bone_envelopes:
                        raise Unsupported('armature-parented mesh requires single vertex-group ARMATURE modifier')
                    location,rotation,scale=decompose_trs(o.world_matrix())
                    rig_attach,skin_geometry=skin_binding(o,arm)
                    skip_armature=True
                else:
                    raise Unsupported('unsupported armature parenting mode')
            elif o.parent is not None:
                o.world_matrix() # validate acyclic hierarchy
                current=o
                while current is not None:
                    if current.type not in ('MESH','EMPTY') or current.tracks or not current.linked:raise Unsupported('parenting requires static linked mesh/empty hierarchy')
                    current=current.parent
                location,rotation,scale=decompose_trs(o.matrix_parent_inverse @ o.local_matrix())
                parent_name=o.parent.name
            if o.parent is None and o.type=='MESH':
                mods=[m for m in o.modifiers if m.type=='ARMATURE']
                if mods:
                    if len(mods)!=1 or mods[0].object is None or mods[0].object.type!='ARMATURE' or not mods[0].object.linked or not mods[0].use_vertex_groups or mods[0].use_bone_envelopes or o.tracks:
                        raise Unsupported('unparented armature modifier options')
                    rig_attach,skin_geometry=skin_binding(o,mods[0].object);skip_armature=True
            obj=dict(name=o.name,kind=o.type,location=location,rotation=rotation,scale=scale,visible=not o.hide_render,parent=parent_name,rig_attach=rig_attach)
            if o.type in ('MESH','EMPTY'):
                m=o.data
                # No per-face material indices are representable natively, so
                # every face uses slot 0; further slots are unused (as in Blender).
                slot0=m.materials[0] if m is not None and m.materials else None
                for channel,points in o.tracks.items():
                    index=next(iter(points.values())).index
                    if index!=-1 and any(any(v.value[i]!=getattr(o,channel)[i] for i in range(3) if i!=index) for v in points.values()): raise Unsupported('changing unkeyed components')
                obj.update((skin_geometry if skin_geometry is not None else geometry(o,set(),skip_armature=skip_armature)) if o.type=='MESH' else dict(primitive=None),material=(slot0.dump() if slot0 is not None else Material('default').dump()) if o.type=='MESH' else None,tracks={k:[dict(frame=f,**v.__dict__) for f,v in sorted(points.items())] for k,points in o.tracks.items()})
            elif o.type=='CAMERA':
                obj['data'],obj['tracks']=o.data.dump()
                obj['active_camera']=o is scene.camera
                obj['camera_samples']=camera_samples(o)
            else:
                if o.tracks:raise Unsupported('animated light')
                obj['data']=o.data.__dict__
            objects.append(obj)
        if len({o['name'] for o in objects})!=len(objects): raise Unsupported('duplicate object names')
        if render.film_transparent or scene.view_settings.gamma!=1 or scene.view_settings.look != 'None' or scene.view_settings.view_transform not in ('AgX','Standard'): raise Unsupported('unmapped render/color settings')
        if render.engine not in ('CYCLES','BLENDER_EEVEE','BLENDER_EEVEE_NEXT','BLENDER_WORKBENCH'):raise Unsupported('render engine')
        w=scene.world
        if w is not None and (not isinstance(w,World) or len(w.node_tree.nodes)!=1):raise Unsupported('world node graph')
        bg=w.node_tree.nodes[0].inputs if w is not None else {'Color':Record(default_value=(0,0,0,1)),'Strength':Record(default_value=0.)}
        auto=any(o.__dict__.get('_auto_smooth') is not None for o in data.objects if o.linked)
        return dict(default_glb_unsupported=unapplied_glb_reason() or ('Smooth by Angle modifier applied for renders, not by default glTF' if auto and auto_smooth_mode[0]!='base' else None) or ('glTF export samples the IK pose of the armature action' if any_pose_keyed() else None),
            default_render_unsupported='Smooth by Angle modifier skipped by the source glTF export' if auto and auto_smooth_mode[0]=='base' else None,
            objects=objects,rigs=rigs,world_color=list(bg['Color'].default_value[:3]),world_strength=bg['Strength'].default_value,
            timeline=dict(fps=render.fps/render.fps_base,start_frame=scene.frame_start,end_frame=scene.frame_end),
            settings=dict(width=render.resolution_x*render.resolution_percentage//100,height=render.resolution_y*render.resolution_percentage//100,samples=scene.cycles.samples,frame=scene.frame_current,look=scene.view_settings.view_transform,exposure=scene.view_settings.exposure,denoise=scene.cycles.use_denoising))
    with contextlib.redirect_stdout(sys.stderr): exec(compile(tree,'<bpy-compat>','exec'),{'__name__':'__main__','__nb_uniform_smooth':uniform_smooth,'__nb_translate_axis':translate_axis,'__nb_recalc_all':recalc_all})
    if Registry.attempted_custom_nodes:raise Unsupported('custom node graph (including attempted caught construction)')
    if Unsupported.raised:raise Unsupported(f'unsupported operation caught by the script: {Unsupported.raised[0]}')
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

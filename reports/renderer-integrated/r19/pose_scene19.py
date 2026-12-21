"""Inspect dependency-graph poses in the original v13 project, without writing or rendering it."""
import bpy,sys,json
from pathlib import Path
from mathutils import Vector
scene=bpy.context.scene
assert (scene.frame_start,scene.frame_end)==(0,180)
assert bpy.app.build_hash==b'02f0899d78e3'
r=Path(sys.argv[-1])
ir=json.loads(Path('.integrate/rr15/film13/scene.json').read_text())
visibility={}
for name,v in ir['ray_visibility'].items():
    obj=bpy.data.objects[name]
    rays=['camera','diffuse','glossy','transmission','shadow']
    actual={k:getattr(obj,'visible_'+k) for k in rays}
    visibility[name]=dict(kind=obj.type,control=v,observed=actual,hidden=sum(1<<i for i,k in enumerate(rays) if not actual[k]))
rows=[]
for i in range(181):
    scene.frame_set(i)
    graph=bpy.context.evaluated_depsgraph_get()
    obj=scene.camera.evaluated_get(graph)
    mat=obj.matrix_world
    objects={key:list(bpy.data.objects[key].evaluated_get(graph).matrix_world.translation)
             for key,value in visibility.items() if value['kind']=='MESH'}
    rows.append(dict(frame=i,eye=list(mat.translation),direction=list(mat.to_quaternion() @ Vector((0,0,-1))),
        objects=objects,lens=obj.data.lens,sensor_width=obj.data.sensor_width))
r.write_text(json.dumps(dict(visibility=visibility,poses=rows),separators=(',',':'))+'\n')

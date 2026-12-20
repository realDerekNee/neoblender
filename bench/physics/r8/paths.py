import bpy
from mathutils import Vector
s=bpy.context.scene
deps=bpy.context.evaluated_depsgraph_get()
lamp=s.objects['Point.001'].matrix_world.translation
for pos in [(-10.04,2.36,6.43),(-1.09,8.44,8.44),(-9.62,10.38,10.05)]:
 d=(lamp-Vector(pos)).normalized()
 a=Vector(pos)+d*.015
 print(pos,'lamp',lamp)
 for i in range(6):
    hit,p,n,j,o,mat=s.ray_cast(deps,a,d,distance=(lamp-a).length)
    if not hit:break
    ob=o.evaluated_get(deps)
    try:m=ob.material_slots[ob.data.polygons[j].material_index].material.name
    except Exception:m='?'
    print(o.name,j,m,round((lamp-p).length,3))
    a=p+d*.001

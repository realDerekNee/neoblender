"""The wall an interior is filmed through (tests: blender -b --factory-startup --python test_clip_wall.py).

The film's camera stands behind it with a clip start of a metre or two and never sees it; the live view and the path
tracer have no such clip. Taken out, as it was before, the wall no longer kept the daylight out of the path tracer's
room: Italian Flat rendered five times too bright. So its faces stay, turned away from the camera and drawn from that
side only: the camera looks through their backs, the light of the room and the sky's meets their fronts.
"""
import bmesh
import numpy as np


def turn_away(me, faces, matrix):
    """Give the faces numbered `faces` one-sided materials and turn those that look at the camera; `matrix` (4, 4)
    takes the mesh into the camera's space. Other faces keep their corners."""
    copies = {}

    def one_sided(i):
        mat = me.materials[i] if i < len(me.materials) else None
        if mat not in copies:
            new = mat.copy() if mat else None
            if new:
                new.name = mat.name + " one-sided"
                new.use_backface_culling = True
                new["nb_wall"] = 1  # for a tracer that knows no sides: leave it out
            me.materials.append(new)
            copies[mat] = len(me.materials) - 1
        return copies[mat]

    slots = {f: one_sided(me.polygons[f].material_index) for f in faces}
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    turned = [bm.faces[f] for f in faces]
    for f in turned:
        f.material_index = slots[f.index]
    turned = [g for g in bmesh.ops.split(bm, geom=turned)["geom"] if isinstance(g, bmesh.types.BMFace)]
    m = np.asarray(matrix, dtype=np.float64)
    for f in turned:
        p = np.array([v.co for v in f.verts], dtype=np.float64) @ m[:3, :3].T + m[:3, 3]
        if np.dot(np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0), p.mean(axis=0)) < 0:
            f.normal_flip()
    bm.to_mesh(me)
    bm.free()

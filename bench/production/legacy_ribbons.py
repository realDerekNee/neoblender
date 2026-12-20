"""Triangle fallback for evaluated legacy hair in mixed transmission scenes."""
import numpy as np


def ribbons(points, camera, root, tip, shape, close):
    # co_hair pads trimmed child paths with zero vectors. Never connect a
    # cut tip to (0,0,0). Keep a real root at the origin.
    live = np.any(points != 0, axis=2)
    # A strand may pass through the origin before its last knot.
    live = np.logical_or.accumulate(live[:, ::-1], axis=1)[:, ::-1]
    delta = np.diff(points, axis=1)
    length = np.linalg.norm(delta, axis=2) * live[:, 1:]
    arc = np.column_stack((np.zeros(len(points), np.float32), length.cumsum(axis=1)))
    t = arc / np.maximum(arc[:, -1:], 1e-20)
    exponent = 1 + shape if shape < 0 else 1 / max(1 - shape, 1e-6)
    radii = tip + (root - tip) * np.power(1 - t, exponent)
    if close:
        radii[t >= 1] = 0
    tangents = np.zeros_like(points)
    delta *= live[:, 1:, None]
    tangents[:, :-1] += delta
    tangents[:, 1:] += delta

    def unit(a):
        return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-20)

    side = unit(np.cross(tangents, camera - points))
    normal = unit(np.cross(side, tangents))
    vertices = np.zeros((*t.shape, 2, 8), np.float32)
    vertices[:, :, :, :3] = points[:, :, None] + (side * radii[:, :, None])[:, :, None] * np.array(
        [-1, 1], np.float32
    )[:, None]
    vertices[:, :, :, 3:6] = normal[:, :, None]
    vertices[:, :, :, 6] = (0, 1)
    vertices[:, :, :, 7] = t[:, :, None]
    # Avoid degenerate triangles at closed tips.
    i, j = np.where(length > 1e-10)
    a = vertices[i, j]
    b = vertices[i, j + 1]
    triangles = np.concatenate((
        np.stack((a[:, 0], a[:, 1], b[:, 0]), axis=1)[radii[i, j] > 0],
        np.stack((b[:, 0], a[:, 1], b[:, 1]), axis=1)[radii[i, j + 1] > 0],
    ))
    return triangles


def paths(obj, camera, remaining):
    for mod in obj.modifiers:
        if mod.type != "PARTICLE_SYSTEM" or not mod.show_render:
            continue
        ps = mod.particle_system
        s = ps.settings
        if s.type != "HAIR" or s.render_type != "PATH":
            continue
        parents, children = len(ps.particles), len(ps.child_particles)
        start, count = (parents, children) if children else (0, parents)
        steps = (1 << s.render_step) + 1
        if not count:
            continue
        if 2 * count * (steps - 1) > remaining or steps > 65536:
            raise ValueError("legacy hair exceeds shared triangle budget")
        if not 1 <= s.material <= len(obj.material_slots):
            continue
        mat = obj.material_slots[s.material - 1].material
        if not mat:
            continue
        # Blender returns world coordinates, but hair radii are object-space
        # diameters before the emitter transform.
        scale = 0.5 * s.radius_scale * abs(obj.matrix_world.to_3x3().determinant()) ** (1 / 3)
        batch = max(1, 65536 // steps)
        for first in range(start, start + count, batch):
            positions = np.array([
                [ps.co_hair(object=obj, particle_no=i, step=j) for j in range(steps)]
                for i in range(first, min(start + count, first + batch))
            ], np.float32)
            yield mat, ribbons(positions, np.asarray(camera, np.float32),
                               s.root_radius * scale, s.tip_radius * scale, s.shape, s.use_close_tip)

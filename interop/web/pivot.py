"""What the viewer's orbit turns around.

The viewer takes the middle of the scene's bounding box, as far ahead of the film's camera as that lies. For a room
or a diorama that is its middle. A field with hills all round has it anywhere: 2 cm in front of DOGWALK's camera (any
drag left the camera inside the snow), 490 m ahead in Red Autumn (10 degrees carried it 85 m, past the walker it
films). Where the box's middle lies nearer or farther than everything in the frame, the orbit gets a centre of its
own: where the camera focuses, or else the nearer quarter of what stands in the middle of the frame.
"""
import numpy as np


def centre_distance(box, focus, frame, middle):
    """Distance of the orbit's centre along the view, or None to leave it to the viewer.

    `box`: that of the bounding box's middle (negative: behind the camera). `focus`: the lens', or None. `frame`,
    `middle`: distances of what is seen over the whole frame and over the middle half of it."""
    frame, middle = np.asarray(frame, float), np.asarray(middle, float)
    if len(frame) < 8 or frame.min() <= box <= frame.max():
        return None
    if focus and frame.min() <= focus <= frame.max():
        return float(focus)
    return float(np.percentile(middle if len(middle) else frame, 25))


def seen(scene, depsgraph, share, n=15):
    """Distances along the view of what a grid of rays over the middle `share` of the frame meets."""
    from mathutils import Vector

    cam = scene.camera
    corner = [cam.matrix_world @ p for p in cam.data.view_frame(scene=scene)]  # right top, right bottom, left bottom, left top
    at = cam.matrix_world.translation
    ahead = (cam.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized()
    out = []
    for i in range(n):
        for j in range(n):
            u, v = (0.5 + (k / (n - 1) - 0.5) * share for k in (i, j))
            d = ((corner[2].lerp(corner[1], u)).lerp(corner[3].lerp(corner[0], u), v) - at).normalized()
            hit, where, *_ = scene.ray_cast(depsgraph, at + d * cam.data.clip_start, d)
            if hit:
                out.append((where - at).dot(ahead))
    return out

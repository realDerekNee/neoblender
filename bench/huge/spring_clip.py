"""One second on the source Autumn armature, without writing to the .blend."""

from math import radians, sin, tau

import bpy
import spring_take
from mathutils import Matrix, Vector

STEPS = tuple(range(5, 30))
BONES = tuple(f"scarf_front_{i}" for i in range(1, 4))
SCARF = spring_take.SCARF


def rig(scene):
    camera = scene.camera
    origin = camera.matrix_world.copy()
    root, scarf = spring_take.rig(scene)
    root.animation_data_clear()
    camera.animation_data_clear()
    bones = bpy.data.objects["RIG-autumn"].pose.bones
    driven = scarf.modifiers[0].object.pose.bones
    for key in BONES:
        if (
            bones[key].constraints
            or bones[key].rotation_mode != "ZYX"
            or not driven[key].bone.use_deform
            or not scarf.vertex_groups.get(key)
            or not any(
                c.type == "COPY_TRANSFORMS" and c.subtarget == key
                for c in driven[key].constraints
            )
        ):
            raise ValueError(("Spring armature changed", key))
    base = [bones[key].rotation_euler.copy() for key in BONES]
    poses = []
    for step, frame in enumerate(STEPS):
        t = step / 24
        phase = tau * t
        offset = Vector((0.104 * t, -0.027 * t, 0.023 * sin(phase)))
        pivot = spring_take.PIVOT
        root.matrix_world = (
            Matrix.Translation(pivot + offset)
            @ Matrix.Rotation(radians(8 * sin(phase)), 4, "Z")
            @ Matrix.Translation(-pivot)
        )
        camera.location = origin.translation + origin.to_3x3().normalized() @ Vector(
            (0.084 * t, 0.006 * sin(phase), -0.016 * t)
        )
        for obj, key in (
            (root, "location"),
            (root, "rotation_euler"),
            (camera, "location"),
        ):
            obj.keyframe_insert(data_path=key, frame=frame)
        # Give each successive link a phase lag and keep frame 5 identical
        # to the unmodified armature. Leave the copy constraints, skinning,
        # corrective smoothing and subdivision stack intact.
        for j, key in enumerate(BONES):
            bone = bones[key]
            angle = radians(24 - 4 * j) * (sin(phase * 1.5 - j * 0.55) + sin(j * 0.55))
            bone.rotation_euler = base[j]
            bone.rotation_euler.x += angle
            bone.rotation_euler.z += radians(9) * sin(phase)
            bone.keyframe_insert(data_path="rotation_euler", frame=frame)
        poses.append(
            (
                root.location.copy(),
                root.rotation_euler.copy(),
                camera.location.copy(),
                [bones[k].rotation_euler.copy() for k in BONES],
            )
        )
    scene.frame_set(STEPS[0])
    return root, (scarf, root, poses)


def advance(scene, track, step, full=False):
    if full or step == 0:
        scene.frame_set(STEPS[step])
        return
    _, root, poses = track
    loc, rot, eye, angles = poses[step]
    # This take keys every frame. Apply the keyed channels directly to the
    # live graph, with no interpolation, then let Blender resolve constraints.
    scene.frame_current = STEPS[step]
    root.location = loc
    root.rotation_euler = rot
    scene.camera.location = eye
    bones = bpy.data.objects["RIG-autumn"].pose.bones
    for name, value in zip(BONES, angles, strict=True):
        bones[name].rotation_euler = value
    bpy.context.view_layer.update()


def state(scene, control, camera=None):
    pose = spring_take.state(scene, control, camera)
    rig = bpy.data.objects["scarf_rig"].evaluated_get(
        bpy.context.evaluated_depsgraph_get()
    )
    pose["deform"] = {k: [list(r) for r in rig.pose.bones[k].matrix] for k in BONES}
    return pose

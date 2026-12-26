"""Headless Blender regression: near/far bounds remain stable for small scenes.

Run: blender --background --factory-startup --python neoblender_bridge/test_camera_clip.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
from mathutils import Vector
from compiler import _build_camera, _build_animations

scene = bpy.context.scene
small = (Vector((-1, -1, -1)), Vector((1, 1, 1)))
large = (Vector((-800, -800, -800)), Vector((800, 800, 800)))
cam = _build_camera(scene, {"id": "small", "position": [4, -4, 3]}, {}, small)
assert abs(cam.data.clip_start - .01) < 1e-5
assert cam.data.clip_end == 1000.0
cam = _build_camera(scene, {"id": "large", "position": [0, -2750, 0]}, {}, large)
assert cam.data.clip_end > 3550.0
cam = _build_camera(scene, {"id": "explicit", "position": [0, -2750, 0], "clip_start": 5.0, "clip_end": 3500.0}, {}, large)
assert cam.data.clip_start == 5.0 and cam.data.clip_end == 3500.0
print("camera clipping regression: small defaults, large bounds, explicit planes OK")

# Animate lens data on one specific camera, independent of the active one.
spec = {"id": "macro", "position": [0, -3, 0], "target": [0, 0, 0], "dof_focus_dist": .021}
macro = _build_camera(scene, spec, {}, animate_dof=True)
assert macro.data.dof.use_dof
assert abs(macro.data.dof.focus_distance - .021) < 1e-6
untouched = cam.data.lens
tracks = [
    {"target_id": "macro", "channel": {"kind": kind}, "keyframes": [
        {"frame": f, "value": [v] * 3, "easing": {"type": "linear"}}
        for f, v in [(3, end), (1, start)]
    ]}
    for kind, start, end in [
        ("camera_lens", 35, 75),
        ("camera_focus", .016, .032),
        ("camera_fstop", 1, 4),
    ]
]
_build_animations(scene, tracks, {}, {"macro": macro, "explicit": cam}, {macro.name: spec}, {}, {})
scene.frame_set(2)
assert abs(macro.data.lens - 55.) < 1e-5
assert abs(macro.data.dof.focus_distance - .024) < 1e-6
assert abs(macro.data.dof.aperture_fstop - 2.5) < 1e-5
assert cam.data.lens == untouched and not cam.data.dof.use_dof
print("camera animation regression passed")

# Cycles treats its aperture radius as a distance in scene coordinates.
# Check both stills and interpolated values. A clamp after conversion
# would incorrectly turn an f/2 millimetre camera into at least f/100.
for name, scale in [("mm", .001), ("cm", .01), ("in", .0254), ("ft", .3048), ("m", 1.)]:
    scene.unit_settings.scale_length = scale
    values = dict(spec, id=name, dof_fstop=2.8, dof_focus_dist=.75 / scale)
    obj = _build_camera(scene, values, {})
    d = obj.data
    assert abs(d.dof.aperture_fstop / scale - 2.8) < 1e-5
    assert abs(d.dof.focus_distance * scale - .75) < 1e-5
    assert abs(d.get("neoblender_aperture_scale", 1.0) - scale) < 1e-7
    keys = [dict(tracks[-1], target_id=name)]
    _build_animations(scene, keys, {}, {name: obj}, {obj.name: values}, {}, {})
    for frame, physical in [(1, 1.), (2, 2.5), (3, 4.)]:
        scene.frame_set(frame)
        assert abs(d.dof.aperture_fstop / scale - physical) < 1e-5
        assert abs(d.lens - 50.) < 1e-6
        assert abs(d.dof.focus_distance * scale - .75) < 1e-5
print("physical camera aperture across five scene units passed")

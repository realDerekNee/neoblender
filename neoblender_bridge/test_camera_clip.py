"""Headless Blender regression: near/far bounds remain stable for small scenes.

Run: blender --background --factory-startup --python neoblender_bridge/test_camera_clip.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
from mathutils import Vector
from compiler import _build_camera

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

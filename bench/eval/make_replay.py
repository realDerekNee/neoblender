#!/usr/bin/env python3
"""Generate the offline replay fixtures in bench/eval/replay/ (no model calls).

Sets (each <set>/<task>/<track>/s0.md is a model "reply"; s0.repair.md is the reply to the repair turn):
  ref     the reference solutions, fenced as the output contract asks              -> must pass
  alt     different-but-correct constructions for 10 tasks (a few lenient cases)    -> should pass
  near    almost-right solutions: one plausible mistake per task x track           -> must fail
  broken  replies that do not run (typo'd op, syntax error, legacy API, missing export, prose
          without code); s0.repair.md is the reference                              -> fail at Pass@1, pass after repair

    python bench/eval/make_replay.py            # rewrites bench/eval/replay/{ref,alt,near,broken}
"""

import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import score  # noqa: E402

REPLAY = os.path.join(score.EVAL_DIR, "replay")
FENCE = {"hb": "hb", "bpy": "python"}


def fenced(code, track, preface=""):
    return (preface + "\n\n" if preface else "") + f"```{FENCE[track]}\n{code.strip()}\n```\n"


def mutate(src, edits, where):
    for old, new in edits:
        if old not in src:
            raise SystemExit(f"{where}: pattern not found: {old!r}")
        src = src.replace(old, new, 1)
    return src


# ---------------------------------------------------------------- near-miss mutations (task, track) -> (why, edits)
NEAR = {
    ("hs01_plate_holes", "hb"): ("center hole radius 0.15 instead of 0.2", [("cyl(0.2, 0.3", "cyl(0.15, 0.3")]),
    ("hs01_plate_holes", "bpy"): ("center hole radius 0.15 instead of 0.2", [("cut(plate, 0.2,", "cut(plate, 0.15,")]),
    ("hs02_rounded_block", "hb"): ("forgot the fillet (sharp box)", [(' | bevel(0.08, sel="all", segs=4)', "")]),
    ("hs02_rounded_block", "bpy"): ("bevel left at 1 segment: a 45 deg chamfer, not a round fillet", [("bev.segments = 4", "bev.segments = 1")]),
    ("hs03_hollow_cup", "hb"): ("forgot to hollow it (solid cylinder)", [("  | cut(cyl(0.37, 0.8, segs=48) | move(0, 0, 0.03))\n", "")]),
    ("hs03_hollow_cup", "bpy"): ("cavity not raised by the floor thickness: no bottom", [("location=(0, 0, 0.03 + 0.4)", "location=(0, 0, 0.4)")]),
    ("hs04_vase_revolve", "hb"): ("profile given as (z, r) instead of (r, z)",
                                  [("[(0, 0), (0.30, 0), (0.36, 0.25), (0.28, 0.60), (0.16, 0.85), (0.20, 1.00), (0, 1.00)]",
                                    "[(0, 0), (0, 0.30), (0.25, 0.36), (0.60, 0.28), (0.85, 0.16), (1.00, 0.20), (1.00, 0)]")]),
    ("hs04_vase_revolve", "bpy"): ("profile given as (z, r) instead of (r, z)", [("bm.verts.new((r, 0.0, z))", "bm.verts.new((z, 0.0, r))")]),
    ("hs05_loft_tower", "hb"): ("upper sections not rotated (no twist)",
                                [("[(-0.128109, -0.478109, 1.0), (0.478109, -0.128109, 1.0), (0.128109, 0.478109, 1.0), (-0.478109, 0.128109, 1.0)]",
                                  "[(-0.35, -0.35, 1.0), (0.35, -0.35, 1.0), (0.35, 0.35, 1.0), (-0.35, 0.35, 1.0)]"),
                                 ("[(0.073205, -0.273205, 2.0), (0.273205, 0.073205, 2.0), (-0.073205, 0.273205, 2.0), (-0.273205, -0.073205, 2.0)]",
                                  "[(-0.2, -0.2, 2.0), (0.2, -0.2, 2.0), (0.2, 0.2, 2.0), (-0.2, 0.2, 2.0)]")]),
    ("hs05_loft_tower", "bpy"): ("upper sections not rotated (no twist)", [("(1.0, 0.7, 30.0), (2.0, 0.4, 60.0)", "(1.0, 0.7, 0.0), (2.0, 0.4, 0.0)")]),
    ("hs06_lbracket_extrude", "hb"): ("forgot the holes", [('  | cut(cyl(0.025, 0.2, segs=32), at=[(0.35, 0.05, 0.025), (0.05, 0.3, 0.025)])\n', "")]),
    ("hs06_lbracket_extrude", "bpy"): ("holes drilled at (0.3, 0.05) / (0.05, 0.35)", [("[(0.35, 0.05), (0.05, 0.3)]", "[(0.3, 0.05), (0.05, 0.35)]")]),
    ("hs07_gear_radial", "hb"): ("8 teeth instead of 12", [("array_radial(12)", "array_radial(8)")]),
    ("hs07_gear_radial", "bpy"): ("teeth not rotated to face outward", [(", rotation=(0, 0, a))", ")")]),
    ("hs08_bent_pipe", "hb"): ("radius/diameter confusion (r = 0.03)", [("r=0.06,", "r=0.03,")]),
    ("hs08_bent_pipe", "bpy"): ("radius/diameter confusion (bevel_depth = 0.03)", [("cu.bevel_depth = 0.06", "cu.bevel_depth = 0.03")]),
    ("hs09_ladder_array", "hb"): ("6 rungs instead of 7", [("array_linear(7,", "array_linear(6,")]),
    ("hs09_ladder_array", "bpy"): ("rungs start at z = 0 (off by one)", [("location=(0, 0, 0.25 * (i + 1))", "location=(0, 0, 0.25 * i)")]),
    ("sc01_table", "hb"): ("legs at the very corners (no 0.05 inset)", [("(-0.52, -0.32, 0), (0.52, -0.32, 0), (-0.52, 0.32, 0), (0.52, 0.32, 0)",
                                                                       "(-0.57, -0.37, 0), (0.57, -0.37, 0), (-0.57, 0.37, 0), (0.57, 0.37, 0)")]),
    ("sc01_table", "bpy"): ("legs at the very corners (no 0.05 inset)", [("x = sx * (0.6 - 0.05 - 0.03)", "x = sx * (0.6 - 0.03)"),
                                                                        ("y = sy * (0.4 - 0.05 - 0.03)", "y = sy * (0.4 - 0.03)")]),
    ("sc02_shelf_align", "hb"): ("red cube flush with the back edge instead of the front", [('align(board, x="min", y="min")', 'align(board, x="min", y="max")')]),
    ("sc02_shelf_align", "bpy"): ("items sit inside the board (placed on its center plane)", [("top = 1.0 + 0.04", "top = 1.02")]),
    ("sc03_colonnade", "hb"): ("middle row of columns missing", [("  (-2.25,  0.0, 0.2), (-0.75,  0.0, 0.2), (0.75,  0.0, 0.2), (2.25,  0.0, 0.2),\n", "")]),
    ("sc03_colonnade", "bpy"): ("default startup scene not cleared (2 m cube, camera, light remain)",
                                [("bpy.ops.wm.read_factory_settings(use_empty=True)", "")]),
    ("sc04_row_beside", "hb"): ("no gaps between the cubes", [("gap=0.1", "gap=0"), ("gap=0.1", "gap=0"), ("gap=0.1", "gap=0")]),
    ("sc04_row_beside", "bpy"): ("no gaps between the cubes", [("x += s + 0.1", "x += s")]),
    ("sc05_snowman", "hb"): ("nose on the back (+Y) side", [("rot(90, 0, 0) | move(0, -0.345, 1.92)", "rot(-90, 0, 0) | move(0, 0.345, 1.92)")]),
    ("sc05_snowman", "bpy"): ("nose on the back (+Y) side", [("location=(0, -0.22 - 0.125, head_center), rotation=(math.radians(90), 0, 0)",
                                                             "location=(0, 0.22 + 0.125, head_center), rotation=(math.radians(-90), 0, 0)")]),
    ("sc06_benches_radial", "hb"): ("benches not rotated to face the table", [("  rot=[(0, 0, 0), (0, 0, 60), (0, 0, 120), (0, 0, 180), (0, 0, 240), (0, 0, 300)],\n", "")]),
    ("sc06_benches_radial", "bpy"): ("benches not rotated to face the table", [(",\n                                    rotation=(0, 0, a))", ")")]),
    ("ml01_product_shot", "hb"): ("key light 30 W instead of 300 W", [("energy=300", "energy=30")]),
    ("ml01_product_shot", "bpy"): ("key light 30 W instead of 300 W", [("key_data.energy = 300", "key_data.energy = 30")]),
    ("ml02_glass_neon", "hb"): ("emission strength 1 instead of 10", [("emission_strength=10", "emission_strength=1")]),
    ("ml02_glass_neon", "bpy"): ("glass IOR 1.5 instead of 1.45", [('b.inputs["IOR"].default_value = 1.45', 'b.inputs["IOR"].default_value = 1.5')]),
    ("ml03_three_point", "hb"): ("rim light in front of the subject", [("pos=(0, 2.5, 2.8)", "pos=(0, -2.5, 2.8)")]),
    ("ml03_three_point", "bpy"): ("rim light in front of the subject", [('("rim", (0, 2.5, 2.8), 250)', '("rim", (0, -2.5, 2.8), 250)')]),
    ("ml04_sun_colors", "hb"): ("35 mm lens instead of 50 mm", [("lens=50", "lens=35")]),
    ("ml04_sun_colors", "bpy"): ("sun direction flipped (light travels upward)", [("Vector((-0.5, -0.3, -0.8))", "Vector((0.5, 0.3, 0.8))")]),
    ("an01_turntable", "hb"): ("spins clockwise", [("deg=360", "deg=-360")]),
    ("an01_turntable", "bpy"): ("default Bezier easing instead of constant speed", [("make_linear(piece)", "pass")]),
    ("an02_slide_lift", "hb"): ("second leg written as a relative move (relative to rest, not to the slide's end)",
                                [('anim(block, 40..60, from_pos=(1, 0, 0), to_pos=(1, 0, 0.5), ease="linear")',
                                  'anim(block, 40..60, move=(0, 0, 0.5), ease="linear")')]),
    ("an02_slide_lift", "bpy"): ("default Bezier easing instead of constant speed", [("make_linear(block)", "pass")]),
    ("an03_bob_oscillate", "hb"): ("one bob cycle over the clip instead of two (period 4 s)", [("freq=2", "freq=1")]),
    ("an03_bob_oscillate", "bpy"): ("period 4 s instead of 2 s", [("2 * math.pi * f / 60", "2 * math.pi * f / 120")]),
    ("an04_orbit_camera", "hb"): ("SKILL.md example values kept (elev 25, radius 3)", [("elev=17.354, radius=4.190763", "elev=25, radius=3.0")]),
    ("an04_orbit_camera", "bpy"): ("no Track To constraint: camera keeps looking straight down", [("track = cam.constraints.new('TRACK_TO')\ntrack.target = target\ntrack.track_axis = 'TRACK_NEGATIVE_Z'\ntrack.up_axis = 'UP_Y'\n", "")]),
    ("an05_ik_reach", "hb"): ("IK target ends at z = 0.9 instead of 0.6", [("to=(0.5, 0.5, 0.6)", "to=(0.5, 0.5, 0.9)")]),
    ("an05_ik_reach", "bpy"): ("IK target ends at z = 0.9 instead of 0.6", [("target.location = (0.5, 0.5, 0.6)", "target.location = (0.5, 0.5, 0.9)")]),
}

# ---------------------------------------------------------------- alternative constructions (should pass)
ALT = {
    ("hs01_plate_holes", "hb"): ("five separate cuts placed with move()", '''
plate = box(1.2, 0.8, 0.1) | ground()
  | cut(cyl(0.2, 0.5, segs=48) | move(0, 0, 0.05))
  | cut(cyl(0.05, 0.5, segs=32) | move(0.45, 0.25, 0.05))
  | cut(cyl(0.05, 0.5, segs=32) | move(-0.45, 0.25, 0.05))
  | cut(cyl(0.05, 0.5, segs=32) | move(0.45, -0.25, 0.05))
  | cut(cyl(0.05, 0.5, segs=32) | move(-0.45, -0.25, 0.05))
  | mat("brushed_steel")
'''),
    ("hs03_hollow_cup", "hb"): ("the documented idiom shell(0.03, open=\"top\") (lenient: hb shell miter thickens the bottom rim)", '''
cup = cyl(0.4, 0.8, segs=64) | shell(0.03, open="top") | ground() | mat("glossy_ceramic")
'''),
    ("sc04_row_beside", "hb"): ("explicit coordinates instead of beside()", '''
c1 = cube(0.2) | ground() | move(0.1, 0, 0)
c2 = cube(0.3) | ground() | move(0.45, 0, 0)
c3 = cube(0.4) | ground() | move(0.9, 0, 0)
c4 = cube(0.5) | ground() | move(1.45, 0, 0)
'''),
    ("an01_turntable", "hb"): ("anim(rot=...) instead of turntable()", '''
timeline(fps=30, frames=120)
piece = box(1.0, 0.3, 0.2) | ground() | merge(cyl(0.1, 0.4, segs=32) | move(0.4, 0, 0.4)) | mat("car_paint")
anim(piece, 0..120, rot=(0, 0, 360), ease="linear")
'''),
    ("ml03_three_point", "hb"): ("lights declared in a different order, no camera preset", '''
light_area("rim", pos=(0, 2.5, 2.8), target=(0, 0, 1.4), energy=250)
light_area("fill", pos=(-2.5, -1.5, 1.8), target=(0, 0, 1.4), energy=150)
light_area("key", pos=(2, -2, 2.5), target=(0, 0, 1.4), energy=400)
pedestal = cyl(0.12, 1.2, segs=48) | ground() | mat("marble")
head = sphere(0.25, segs=64) | move(0, 0, 1.45) | mat("studio_clay")
cam("hero", pos=(0, -4, 1.5), target=(0, 0, 1.4), lens=50)
'''),
    ("hs02_rounded_block", "bpy"): ("bmesh.ops.bevel instead of a Bevel modifier", '''
import bpy
import bmesh

bpy.ops.wm.read_factory_settings(use_empty=True)
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0)
bmesh.ops.scale(bm, vec=(1.0, 0.6, 0.4), verts=bm.verts)
bmesh.ops.translate(bm, vec=(0, 0, 0.2), verts=bm.verts)
bmesh.ops.bevel(bm, geom=list(bm.edges) + list(bm.verts), offset=0.08, segments=4, profile=0.5, affect='EDGES')
me = bpy.data.meshes.new("block")
bm.to_mesh(me)
bm.free()
ob = bpy.data.objects.new("block", me)
bpy.context.scene.collection.objects.link(ob)
mat = bpy.data.materials.new("white_plastic")
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.9, 0.9, 0.9, 1.0)
bsdf.inputs["Roughness"].default_value = 0.8
ob.data.materials.append(mat)
bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
'''),
    ("sc01_table", "bpy"): ("the whole table as one joined mesh built with bmesh", '''
import bpy
import bmesh
from mathutils import Matrix

bpy.ops.wm.read_factory_settings(use_empty=True)
bm = bmesh.new()

def add_box(sx, sy, sz, cx, cy, cz):
    m = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=m)

add_box(1.2, 0.8, 0.05, 0, 0, 0.725)
for x in (-0.52, 0.52):
    for y in (-0.32, 0.32):
        add_box(0.06, 0.06, 0.7, x, y, 0.35)
me = bpy.data.meshes.new("table")
bm.to_mesh(me)
bm.free()
ob = bpy.data.objects.new("table", me)
bpy.context.scene.collection.objects.link(ob)
oak = bpy.data.materials.new("oak")
oak.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.55, 0.36, 0.2, 1.0)
ob.data.materials.append(oak)
bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
'''),
    ("ml04_sun_colors", "bpy"): ("hex colors used as raw sRGB floats (lenient: the checker accepts linear or sRGB)", '''
import bpy
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
for x, hexcol, metallic, rough in [(-1, "D62828", 0.0, 0.5), (0, "2A9D8F", 0.0, 0.3), (1, "1D3557", 0.8, 0.25)]:
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(x, 0, 0.25))
    ob = bpy.context.active_object
    m = bpy.data.materials.new("m_" + hexcol)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = tuple(int(hexcol[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (1.0,)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    ob.data.materials.append(m)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", type='SUN'))
sun.data.energy = 3
sun.rotation_euler = Vector((-0.5, -0.3, -0.8)).to_track_quat('-Z', 'Y').to_euler()
scene.collection.objects.link(sun)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.lens = 50
cam.location = (0, -5, 2)
c = cam.constraints.new('TRACK_TO')
tgt = bpy.data.objects.new("look", None)
tgt.location = (0, 0, 0.25)
scene.collection.objects.link(tgt)
c.target = tgt
scene.collection.objects.link(cam)
scene.camera = cam
bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
'''),
    ("an01_turntable", "bpy"): ("a key on every frame instead of linear interpolation", '''
import bpy
import math

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start, scene.frame_end = 0, 120
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.1), scale=(1.0, 0.3, 0.2))
bar = bpy.context.active_object
bpy.ops.object.transform_apply(scale=True)
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.1, depth=0.4, location=(0.4, 0, 0.4))
post = bpy.context.active_object
bpy.ops.object.select_all(action='DESELECT')
post.select_set(True)
bar.select_set(True)
bpy.context.view_layer.objects.active = bar
bpy.ops.object.join()
for f in range(0, 121):
    bar.rotation_euler.z = 2 * math.pi * f / 120
    bar.keyframe_insert("rotation_euler", index=2, frame=f)
bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
'''),
    ("sc03_colonnade", "bpy"): ("12 independent cylinders from operators (no shared mesh)", '''
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.1), scale=(6, 4, 0.2))
for y in (-1.5, 0.0, 1.5):
    for x in (-2.25, -0.75, 0.75, 2.25):
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.15, depth=2.5, location=(x, y, 1.45))
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 2.8), scale=(6.4, 4.4, 0.2))
bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
'''),
}


# ---------------------------------------------------------------- broken replies (do not run)
PROSE = ("To build this I would start from a primitive, place it with exact coordinates, cut the openings with "
         "boolean differences and finally assign the materials. Let me know if you want me to write the script.")


def _first_code_line(src, needle):
    for ln in src.splitlines():
        if needle in ln and not ln.lstrip().startswith("#"):
            return ln
    return None


def broken_hb(tid, src, k):
    kinds = ["op_typo", "syntax", "undefined", "prose"]
    kind = kinds[k % len(kinds)]
    if kind == "op_typo" and "| mat(" in src:
        return kind, "unknown operator `matl(` instead of `mat(`", fenced(src.replace("| mat(", "| matl(", 1), "hb")
    if kind == "undefined" or (kind == "op_typo"):
        return "undefined", "pipes an undefined variable", fenced(src.rstrip() + "\nextra = cube(0.1) | on(pedestal_top)\n", "hb")
    if kind == "syntax":
        ln = _first_code_line(src, ")")
        bad = ln[:ln.rfind(")")] + ln[ln.rfind(")") + 1:]
        return kind, "unbalanced parenthesis", fenced(src.replace(ln, bad, 1), "hb")
    return kind, "prose, no code block", PROSE + "\n"


def broken_bpy(tid, src, k):
    kinds = ["no_export", "api_typo", "legacy_api", "prose"]
    kind = kinds[k % len(kinds)]
    if kind == "legacy_api" and "make_linear" in src:
        bad = src.replace("    cb = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)\n    for fc in cb.fcurves:",
                          "    for fc in ad.action.fcurves:")
        if bad != src:
            return kind, "Blender 4.x Action.fcurves (removed in 5.x)", fenced(bad, "bpy")
    if kind == "legacy_api":
        ln = _first_code_line(src, "materials.new(")
        if ln:
            var = ln.split("=")[0].strip()
            ind = ln[:len(ln) - len(ln.lstrip())]
            bad = src.replace(ln, ln + f"\n{ind}{var}.node_tree.nodes[\"Principled BSDF\"].inputs[\"Specular\"].default_value = 0.5", 1)
            return kind, "Blender 3.x input name \"Specular\" (renamed in 4.x)", fenced(bad, "bpy")
        kind = "api_typo"
    if kind == "api_typo":
        ln = _first_code_line(src, "primitive_")
        if ln:
            return kind, "nonexistent operator name", fenced(src.replace(ln, ln.replace("primitive_", "add_primitive_", 1), 1), "bpy")
        kind = "no_export"
    if kind == "no_export":
        ln = _first_code_line(src, "export_scene.gltf")
        return kind, "never exports output.glb", fenced(src.replace(ln + "\n", "", 1), "bpy")
    return kind, "prose, no code block", PROSE + "\n"


def write(set_name, tid, track, text, repair=None, sample=0):
    d = os.path.join(REPLAY, set_name, tid, track)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, f"s{sample}.md"), "w").write(text)
    if repair is not None:
        open(os.path.join(d, f"s{sample}.repair.md"), "w").write(repair)


def main():
    for s in ("ref", "alt", "near", "broken"):
        shutil.rmtree(os.path.join(REPLAY, s), ignore_errors=True)
    manifest = {"ref": {}, "alt": {}, "near": {}, "broken": {}}
    for i, tid in enumerate(score.list_tasks()):
        t = score.load_task(tid)
        for track in ("hb", "bpy"):
            src = score.ref_source(t, track)
            ref_reply = fenced(src, track)
            write("ref", tid, track, ref_reply)
            manifest["ref"][f"{tid}/{track}"] = "reference solution"
            if (tid, track) in NEAR:
                why, edits = NEAR[(tid, track)]
                write("near", tid, track, fenced(mutate(src, edits, f"{tid}/{track}"), track))
                manifest["near"][f"{tid}/{track}"] = why
            if (tid, track) in ALT:
                why, code = ALT[(tid, track)]
                write("alt", tid, track, fenced(code, track))
                manifest["alt"][f"{tid}/{track}"] = why
            kind, why, text = (broken_hb if track == "hb" else broken_bpy)(tid, src, i)
            write("broken", tid, track, text, repair=ref_reply)
            manifest["broken"][f"{tid}/{track}"] = f"{kind}: {why}"
    json.dump(manifest, open(os.path.join(REPLAY, "manifest.json"), "w"), indent=1, sort_keys=True)
    for k, v in manifest.items():
        print(f"{k:<7} {len(v)} replies")


if __name__ == "__main__":
    main()

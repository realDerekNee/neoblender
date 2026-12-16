#!/usr/bin/env python3
"""
NeoBlender vs Stock Headless Blender 5.3 (bpy) Benchmark & Verification Suite.
Measures:
  1. Code & Token Efficiency (NeoBlender DSL vs canonical bpy Python)
  2. Cold-Start Eval + GLB Export Latency
  3. 4-View Studio Preview & 3x3 Animation Filmstrip Latency
  4. Built-in Rust PBR Path Tracer vs Blender 5.3 Cycles (Metal GPU)
  5. Persistent Headless Blender Daemon (.blend compilation & roundtrip verification)
  6. MCP Protocol End-to-End Smoke Test & Schema Token Budget
  7. Binary Footprint
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HB_BIN = ROOT / "target" / "release" / "neoblender"
BPY_PY = ROOT / ".venv-bpy" / "bin" / "python"
EXAMPLES = ROOT / "examples"
OUT_DIR = ROOT / "bench" / "outputs"

# Equivalent canonical bpy scripts for head-to-head token & speed benchmarking
BPY_EQUIVALENTS = {
    "01_precision_flange": r'''
import bpy, bmesh, math

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'

def make_pbr(name, color, metallic=0.0, roughness=0.4):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat

mat_floor = make_pbr("checker", (0.78, 0.79, 0.81), 0.0, 0.55)
mat_steel = make_pbr("brushed_steel", (0.64, 0.67, 0.72), 0.94, 0.28)
mat_alum = make_pbr("brushed_aluminum", (0.84, 0.86, 0.89), 0.96, 0.24)
mat_gold = make_pbr("gold", (0.94, 0.74, 0.30), 1.0, 0.16)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.01))
floor = bpy.context.active_object
floor.name = "floor"
floor.scale = (6.0, 6.0, 0.02)
bpy.ops.object.transform_apply(scale=True)
floor.data.materials.append(mat_floor)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.07))
flange = bpy.context.active_object
flange.name = "flange"
flange.scale = (1.2, 0.72, 0.14)
bpy.ops.object.transform_apply(scale=True)
bev = flange.modifiers.new("Bevel", 'BEVEL')
bev.width = 0.025
bev.segments = 2
bpy.ops.object.modifier_apply(modifier=bev.name)

def cut_cyl(target, r, h, loc, segs=32):
    bpy.ops.mesh.primitive_cylinder_add(vertices=segs, radius=r, depth=h, location=loc)
    cutter = bpy.context.active_object
    mod = target.modifiers.new("Cut", 'BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.object = cutter
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter, do_unlink=True)

cut_cyl(flange, 0.20, 0.4, (0, 0, 0.07), 32)
for bx, by in [(-0.42,-0.20), (-0.42,0.20), (0.42,-0.20), (0.42,0.20)]:
    cut_cyl(flange, 0.06, 0.4, (bx, by, 0.07), 20)
flange.data.materials.append(mat_steel)

bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.28, depth=0.16, location=(0, 0, 0.22))
collar = bpy.context.active_object
collar.name = "collar"
cut_cyl(collar, 0.20, 0.4, (0, 0, 0.22), 32)
collar.data.materials.append(mat_alum)

bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.055, depth=0.05, location=(-0.42, -0.20, 0.165))
bolt0 = bpy.context.active_object
bolt0.name = "bolt_0"
bolt0.data.materials.append(mat_gold)
for i, (bx, by) in enumerate([(-0.42,0.20), (0.42,-0.20), (0.42,0.20)], 1):
    b = bpy.data.objects.new(f"bolt_{i}", bolt0.data)
    b.location = (bx, by, 0.165)
    scene.collection.objects.link(b)

light_data = bpy.data.lights.new("key", type='AREA')
light_data.energy = 160
light_data.size = 1.8
light_obj = bpy.data.objects.new("key", light_data)
light_obj.location = (2.5, -2.5, 3.5)
scene.collection.objects.link(light_obj)

cam_data = bpy.data.cameras.new("hero")
cam_data.lens = 55
cam_obj = bpy.data.objects.new("hero", cam_data)
cam_obj.location = (1.8, -1.8, 1.4)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

bpy.ops.export_scene.gltf(filepath="__OUT_GLB__", export_format='GLB')
''',
    "02_studio_product_turntable": r'''
import bpy, math
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start = 0
scene.frame_end = 60

def make_mat(name, color, metallic=0.0, roughness=0.4, transmission=0.0, ior=1.45, emission=None, em_str=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Transmission Weight"].default_value = transmission
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = em_str
    return m

m_floor = make_mat("marble", (0.92, 0.91, 0.89), 0.0, 0.15)
m_walnut = make_mat("walnut", (0.34, 0.21, 0.13), 0.0, 0.40)
m_neon = make_mat("neon", (0.15, 0.92, 1.0), 0.0, 0.2, emission=(0.15, 0.92, 1.0), em_str=8.0)
m_glass = make_mat("glass", (0.91, 0.96, 1.0), 0.0, 0.04, transmission=0.94, ior=1.52)
m_gold = make_mat("gold", (0.94, 0.74, 0.30), 1.0, 0.12)
m_car = make_mat("car_paint", (0.85, 0.11, 0.16), 0.35, 0.20)
m_chrome = make_mat("chrome", (0.95, 0.96, 0.98), 1.0, 0.04)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.01))
fl = bpy.context.active_object; fl.scale = (10, 10, 0.02); fl.data.materials.append(m_floor)

bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.95, depth=0.22, location=(0, 0, 0.11))
plinth = bpy.context.active_object; plinth.data.materials.append(m_walnut)

bpy.ops.mesh.primitive_torus_add(major_radius=0.86, minor_radius=0.018, major_segments=48, minor_segments=14, location=(0, 0, 0.238))
ring = bpy.context.active_object; ring.data.materials.append(m_neon)

bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=0.18, location=(0, 0, 0.62))
orb = bpy.context.active_object; orb.data.materials.append(m_gold)
for f in range(0, 61, 4):
    orb.location = (0, 0, 0.62 + 0.08 * math.sin(2 * math.pi * f / 60.0))
    orb.keyframe_insert(data_path="location", frame=f)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.62, 0.15, 0.40))
acc_b = bpy.context.active_object; acc_b.scale = (0.24, 0.24, 0.36); acc_b.data.materials.append(m_chrome)
acc_b.rotation_euler = (0, 0, 0); acc_b.keyframe_insert(data_path="rotation_euler", frame=0)
acc_b.rotation_euler = (0, 0, math.pi); acc_b.keyframe_insert(data_path="rotation_euler", frame=60)

cam_d = bpy.data.cameras.new("hero"); cam_d.lens = 50
cam_d.dof.use_dof = True; cam_d.dof.aperture_fstop = 2.8; cam_d.dof.focus_distance = 3.6
cam = bpy.data.objects.new("hero", cam_d); scene.collection.objects.link(cam); scene.camera = cam
target = Vector((0, 0, 0.58))
for f in range(0, 61, 3):
    u = f / 60.0
    az = math.radians(-50 + 120 * u)
    el = math.radians(22)
    pos = target + Vector((3.4 * math.cos(el) * math.cos(az), 3.4 * math.cos(el) * math.sin(az), 3.4 * math.sin(el)))
    cam.location = pos
    cam.rotation_euler = (target - pos).to_track_quat('-Z', 'Y').to_euler()
    cam.keyframe_insert(data_path="location", frame=f)
    cam.keyframe_insert(data_path="rotation_euler", frame=f)

bpy.ops.export_scene.gltf(filepath="__OUT_GLB__", export_format='GLB')
''',
    "03_robot_arm_ik": r'''
import bpy, math
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start = 0
scene.frame_end = 60

def make_mat(name, color, metallic=0.0, roughness=0.4, clearcoat=0.0, emission=None, em_str=0.0):
    m = bpy.data.materials.new(name)
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Coat Weight"].default_value = clearcoat
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = em_str
    return m

m_conc = make_mat("concrete", (0.52, 0.53, 0.54), 0.0, 0.85)
m_blk = make_mat("matte_black", (0.07, 0.075, 0.085), 0.75, 0.38)
m_ti = make_mat("titanium", (0.54, 0.52, 0.50), 0.92, 0.30)
m_car = make_mat("car_paint", (0.91, 0.35, 0.11), 0.35, 0.20, clearcoat=1.0)
m_chr = make_mat("chrome", (0.95, 0.96, 0.98), 1.0, 0.04)
m_alu = make_mat("brushed_aluminum", (0.84, 0.86, 0.89), 0.96, 0.24)
m_neon = make_mat("emissive_cyan", (0.15, 0.92, 1.0), 0.0, 0.2, emission=(0.15, 0.92, 1.0), em_str=4.5)
m_oak = make_mat("oak_wood", (0.64, 0.44, 0.25), 0.0, 0.48)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.01))
fl = bpy.context.active_object; fl.name = "floor"; fl.scale = (8, 8, 0.02); fl.data.materials.append(m_conc)

bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.42, depth=0.18, location=(0, 0, 0.09))
ped = bpy.context.active_object; ped.name = "pedestal"; ped.data.materials.append(m_blk)
bev = ped.modifiers.new("Bevel", 'BEVEL'); bev.width = 0.02; bev.segments = 2
bpy.ops.object.modifier_apply(modifier=bev.name)

arm_data = bpy.data.armatures.new("robot_arm")
arm_obj = bpy.data.objects.new("robot_arm", arm_data)
scene.collection.objects.link(arm_obj)
bpy.context.view_layer.objects.active = arm_obj
bpy.ops.object.mode_set(mode='EDIT')

b_base = arm_data.edit_bones.new("base")
b_base.head = (0, 0, 0.18); b_base.tail = (0, 0, 0.55)
b_upper = arm_data.edit_bones.new("upper")
b_upper.head = (0, 0, 0.55); b_upper.tail = (0, 0, 1.25); b_upper.parent = b_base
b_fore = arm_data.edit_bones.new("forearm")
b_fore.head = (0, 0, 1.25); b_fore.tail = (0, 0.65, 1.25); b_fore.parent = b_upper
bpy.ops.object.mode_set(mode='OBJECT')

ik_target = bpy.data.objects.new("ik_target", None)
scene.collection.objects.link(ik_target)
ik_target.location = (0.0, 0.65, 1.25); ik_target.keyframe_insert("location", frame=0)
ik_target.location = (0.55, 0.65, 0.42); ik_target.keyframe_insert("location", frame=30)
ik_target.location = (-0.50, 0.70, 1.05); ik_target.keyframe_insert("location", frame=60)

pbone = arm_obj.pose.bones["forearm"]
con = pbone.constraints.new('IK')
con.target = ik_target
con.chain_count = 3

bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.20, depth=0.37, location=(0, 0, 0.365))
turret = bpy.context.active_object; turret.name = "turret"; turret.data.materials.append(m_ti)
turret.parent = arm_obj; turret.parent_type = 'BONE'; turret.parent_bone = "base"

bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.095, depth=0.78, location=(0, 0, 0.90))
upper = bpy.context.active_object; upper.name = "upper_arm"; upper.data.materials.append(m_car)
upper.parent = arm_obj; upper.parent_type = 'BONE'; upper.parent_bone = "upper"

bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=0.115, location=(0, 0, 1.25))
elbow = bpy.context.active_object; elbow.name = "joint_elbow"; elbow.data.materials.append(m_chr)
elbow.parent = arm_obj; elbow.parent_type = 'BONE'; elbow.parent_bone = "upper"

bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.075, depth=0.70, location=(0, 0.325, 1.25), rotation=(math.pi/2, 0, 0))
fore = bpy.context.active_object; fore.name = "forearm_link"; fore.data.materials.append(m_alu)
fore.parent = arm_obj; fore.parent_type = 'BONE'; fore.parent_bone = "forearm"

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0.68, 1.25))
grip = bpy.context.active_object; grip.name = "gripper"; grip.scale = (0.14, 0.18, 0.10); grip.data.materials.append(m_neon)
grip.parent = arm_obj; grip.parent_type = 'BONE'; grip.parent_bone = "forearm"

bpy.ops.mesh.primitive_cube_add(size=0.28, location=(0.55, 0.65, 0.14))
crate = bpy.context.active_object; crate.name = "target_crate"; crate.data.materials.append(m_oak)
bev2 = crate.modifiers.new("Bevel", 'BEVEL'); bev2.width = 0.02; bev2.segments = 2
bpy.ops.object.modifier_apply(modifier=bev2.name)

for lname, loc, energy, col in [("key", (3.0,-3.2,4.2), 200, (1.0,0.97,0.94)), ("rim", (-2.8,3.0,3.0), 120, (0.74,0.85,1.0))]:
    ld = bpy.data.lights.new(lname, type='AREA'); ld.energy = energy; ld.color = col; ld.size = 2.0
    lo = bpy.data.objects.new(lname, ld); lo.location = loc; scene.collection.objects.link(lo)
    lo.rotation_euler = (Vector((0, 0.2, 0.8)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()

cam_d = bpy.data.cameras.new("hero"); cam_d.lens = 45
cam = bpy.data.objects.new("hero", cam_d); scene.collection.objects.link(cam); scene.camera = cam
cam.location = (2.5, -2.2, 1.75)
cam.rotation_euler = (Vector((0.15, 0.25, 0.78)) - Vector((2.5, -2.2, 1.75))).to_track_quat('-Z', 'Y').to_euler()

bpy.ops.export_scene.gltf(filepath="__OUT_GLB__", export_format='GLB')
''',
    "04_architectural_pavilion": r'''
import bpy, math
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start = 0
scene.frame_end = 60

def make_mat(name, color, metallic=0.0, roughness=0.4):
    m = bpy.data.materials.new(name)
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return m

m_conc = make_mat("concrete", (0.52, 0.53, 0.54), 0.0, 0.85)
m_marb = make_mat("marble", (0.92, 0.91, 0.89), 0.0, 0.15)
m_wht = make_mat("matte_white", (0.91, 0.90, 0.88), 0.0, 0.68)
m_wal = make_mat("walnut", (0.34, 0.21, 0.13), 0.0, 0.40)
m_gold = make_mat("gold", (0.94, 0.74, 0.30), 1.0, 0.14)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.01))
g = bpy.context.active_object; g.scale = (16, 16, 0.02); g.data.materials.append(m_conc)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.12))
plaza = bpy.context.active_object; plaza.scale = (6.0, 4.4, 0.24); plaza.data.materials.append(m_marb)
bpy.ops.object.transform_apply(scale=True)
bev = plaza.modifiers.new("Bevel", 'BEVEL'); bev.width = 0.03; bev.segments = 2
bpy.ops.object.modifier_apply(modifier=bev.name)

bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.18, depth=2.6, location=(-2.4, -1.6, 1.54))
col0 = bpy.context.active_object; col0.data.materials.append(m_wht)
coords = [(-0.8,-1.6),(0.8,-1.6),(2.4,-1.6),(-2.4,1.6),(-0.8,1.6),(0.8,1.6),(2.4,1.6)]
for i, (cx, cy) in enumerate(coords, 1):
    c = bpy.data.objects.new(f"col_{i}", col0.data)
    c.location = (cx, cy, 1.54)
    scene.collection.objects.link(c)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 2.97))
roof = bpy.context.active_object; roof.scale = (6.6, 5.0, 0.26); roof.data.materials.append(m_wal)
bpy.ops.object.transform_apply(scale=True)
bev2 = roof.modifiers.new("Bevel", 'BEVEL'); bev2.width = 0.04; bev2.segments = 2
bpy.ops.object.modifier_apply(modifier=bev2.name)

bpy.ops.mesh.primitive_torus_add(major_radius=0.65, minor_radius=0.16, major_segments=36, minor_segments=18, location=(0, 0, 1.25))
sc = bpy.context.active_object; sc.data.materials.append(m_gold)
sc.rotation_euler = (math.radians(65), 0, math.radians(25))
sc.keyframe_insert("rotation_euler", frame=0)
sc.rotation_euler = (math.radians(65), 0, math.radians(205))
sc.keyframe_insert("rotation_euler", frame=60)

sun_d = bpy.data.lights.new("sun", type='SUN'); sun_d.energy = 4.2; sun_d.color = (1.0, 0.85, 0.66)
sun_o = bpy.data.objects.new("sun", sun_d); scene.collection.objects.link(sun_o)
sun_o.rotation_euler = Vector((-0.7, -0.5, -0.45)).to_track_quat('-Z', 'Y').to_euler()

cam_d = bpy.data.cameras.new("hero"); cam_d.lens = 35
cam = bpy.data.objects.new("hero", cam_d); scene.collection.objects.link(cam); scene.camera = cam
target = Vector((0, 0, 1.3))
for f, pos in [(0, Vector((6.8, -6.2, 2.6))), (60, Vector((4.2, -4.4, 1.7)))]:
    cam.location = pos
    cam.rotation_euler = (target - pos).to_track_quat('-Z', 'Y').to_euler()
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)

bpy.ops.export_scene.gltf(filepath="__OUT_GLB__", export_format='GLB')
''',
}


def approx_tokens(text: str) -> int:
    """o200k_base token count when tiktoken is installed, else the character estimate bench/schema_tokens.py and
    the README use (the old identifier/punctuation count overstated the tool list by about 30 %)."""
    try:
        import tiktoken
        return len(tiktoken.get_encoding("o200k_base").encode(text))
    except ImportError:
        compact = json.dumps(json.loads(text), separators=(",", ":"), ensure_ascii=False) if text.lstrip().startswith(("[", "{")) else text
        return round(len(compact) / 3.376)


def run_timed(cmd, stdin_data=None):
    t0 = time.perf_counter()
    r = subprocess.run(cmd, input=stdin_data, capture_output=True, text=True)
    ms = (time.perf_counter() - t0) * 1000.0
    return r.returncode, ms, r.stdout, r.stderr


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assert HB_BIN.exists(), f"Build release binary first: {HB_BIN}"
    assert BPY_PY.exists(), f"Missing bpy venv: {BPY_PY}"

    hb_size_mb = HB_BIN.stat().st_size / (1024 * 1024)
    print(f"=== NeoBlender Benchmark Suite ===")
    print(f"NeoBlender native binary: {hb_size_mb:.2f} MB ({HB_BIN})\n")

    results = {"binary_mb": round(hb_size_mb, 2), "tasks": {}, "mcp": {}}

    # 1-shot warmup for OS executable page-cache parity (both hb and bpy)
    run_timed([str(HB_BIN), "--version"])
    run_timed([str(BPY_PY), "-c", "import bpy"])

    # Warm up or test each showcase task
    for name, bpy_code in BPY_EQUIVALENTS.items():
        hb_path = EXAMPLES / f"{name}.nb"
        hb_src = hb_path.read_text()

        hb_tok = approx_tokens(hb_src)
        bpy_tok = approx_tokens(bpy_code)
        tok_ratio = bpy_tok / max(hb_tok, 1)

        hb_glb = OUT_DIR / f"{name}_hb.glb"
        bpy_glb = OUT_DIR / f"{name}_bpy.glb"
        quad_png = OUT_DIR / f"{name}_quad.png"
        film_png = OUT_DIR / f"{name}_filmstrip.png"
        pt_png = OUT_DIR / f"{name}_pathtrace.png"
        svg_path = OUT_DIR / f"{name}_blueprint.svg"
        blend_path = OUT_DIR / f"{name}.blend"

        # 1. Cold-Start Build + GLB Export: NeoBlender vs Stock Blender 5.3 (bpy)
        rc_hb, hb_glb_ms, out_hb, err_hb = run_timed([str(HB_BIN), "eval", str(hb_path), "--out", str(hb_glb), "--lint"])
        assert rc_hb == 0, f"hb failed on {name}: {err_hb}"

        bpy_script_file = OUT_DIR / f"{name}_bpy.py"
        bpy_script_file.write_text(bpy_code.replace("__OUT_GLB__", str(bpy_glb)))
        rc_bpy, bpy_glb_ms, _, err_bpy = run_timed([str(BPY_PY), str(bpy_script_file)])
        assert rc_bpy == 0, f"bpy failed on {name}: {err_bpy}"

        # 2. Studio 4-View Quad Preview (512x512)
        rc, quad_ms, _, err = run_timed([str(HB_BIN), "eval", str(hb_path), "--render", str(quad_png), "--view", "quad", "-W", "512", "-H", "512"])
        assert rc == 0, f"quad failed: {err}"

        # 3. 3x3 Animation Filmstrip (for animated scenes) + Blueprint SVG
        film_ms = None
        if "timeline(" in hb_src:
            rc, film_ms, _, err = run_timed([str(HB_BIN), "eval", str(hb_path), "--filmstrip", str(film_png), "-W", "720", "-H", "540"])
            assert rc == 0, f"filmstrip failed: {err}"

        rc, svg_ms, _, err = run_timed([str(HB_BIN), "eval", str(hb_path), "--draw", str(svg_path)])
        assert rc == 0, f"svg failed: {err}"

        # 4. Built-in Rust PBR Path Tracer (640x480, 24 spp + A-Trous Denoiser)
        rc, pt_ms, _, err = run_timed([str(HB_BIN), "eval", str(hb_path), "--pathtrace", str(pt_png), "-W", "640", "-H", "480", "-s", "24"])
        assert rc == 0, f"pathtrace failed: {err}"

        # 5. Native .blend compilation via persistent Blender 5.3 daemon + roundtrip inspect!
        rc, blend_ms, out_b, err_b = run_timed([str(HB_BIN), "eval", str(hb_path), "--blend", str(blend_path)])
        assert rc == 0, f"blend compile failed: {err_b}"
        rc, insp_ms, out_insp, err_insp = run_timed([str(HB_BIN), "inspect", str(blend_path)])
        assert rc == 0, f"blend inspect failed: {err_insp}"
        insp = json.loads(out_insp)

        speedup = bpy_glb_ms / max(hb_glb_ms, 0.1)
        print(
            f"[{name}]\n"
            f"  Tokens:    hb={hb_tok} vs bpy={bpy_tok} ({tok_ratio:.2f}x fewer)\n"
            f"  Build+GLB: hb={hb_glb_ms:.1f}ms vs bpy={bpy_glb_ms:.1f}ms ({speedup:.1f}x faster)\n"
            f"  Quad 512:  {quad_ms:.1f}ms | SVG: {svg_ms:.1f}ms"
            + (f" | 3x3 Filmstrip: {film_ms:.1f}ms" if film_ms else "")
            + f"\n  PathTrace: {pt_ms:.1f}ms (640x480 24spp+denoise)\n"
            f"  .blend:    compile={blend_ms:.1f}ms | roundtrip verified: objs={len(insp.get('objects', []))} mats={len(insp.get('materials', []))} rigs={len(insp.get('armatures', []))}"
        )

        results["tasks"][name] = {
            "hb_tokens": hb_tok,
            "bpy_tokens": bpy_tok,
            "token_reduction_x": round(tok_ratio, 2),
            "hb_build_glb_ms": round(hb_glb_ms, 2),
            "bpy_build_glb_ms": round(bpy_glb_ms, 2),
            "speedup_x": round(speedup, 1),
            "studio_quad_ms": round(quad_ms, 2),
            "filmstrip_ms": round(film_ms, 2) if film_ms else None,
            "pathtrace_640x480_24spp_ms": round(pt_ms, 2),
            "blend_compile_ms": round(blend_ms, 2),
            "blend_verified_objects": len(insp.get("objects", [])),
            "blend_verified_materials": len(insp.get("materials", [])),
            "blend_verified_armatures": len(insp.get("armatures", [])),
        }

    # 6. Render a real Blender 5.3 Cycles GPU comparison still + MP4 video on Showcase 2 & 3!
    cycles_png = OUT_DIR / "02_studio_product_cycles.png"
    rc, cyc_ms, out_cyc, err_cyc = run_timed([
        str(HB_BIN), "eval", str(EXAMPLES / "02_studio_product_turntable.nb"),
        "--cycles", str(cycles_png), "-W", "640", "-H", "480", "-s", "32"
    ])
    assert rc == 0, f"cycles render failed: {err_cyc}"
    print(f"\n[Blender 5.3 Cycles GPU Still] 02_studio_product_turntable -> {cyc_ms:.1f}ms\n  {out_cyc.strip().splitlines()[0]}")
    results["cycles_still_ms"] = round(cyc_ms, 2)

    mp4_path = OUT_DIR / "03_robot_arm_ik.mp4"
    rc, mp4_ms, _, err_mp4 = run_timed([
        str(HB_BIN), "eval", str(EXAMPLES / "03_robot_arm_ik.nb"),
        "--mp4", str(mp4_path), "-W", "640", "-H", "480"
    ])
    assert rc == 0, f"mp4 render failed: {err_mp4}"
    print(f"[MP4 Animation] 03_robot_arm_ik (61 frames @ 640x480) -> {mp4_ms:.1f}ms ({mp4_path.stat().st_size // 1024} KB)")
    results["mp4_61frames_ms"] = round(mp4_ms, 2)

    # 7. MCP End-to-End Test & Schema Token Budget
    mcp_reqs = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "nb_eval",
            "arguments": {"code": "b = box(1,1,1) | bevel(0.1) | ground() | mat(\"gold\")", "reset": True, "lint": True, "preview": "quad"}
        }}),
        json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "nb_tx", "arguments": {"action": "snapshot", "name": "v1"}
        }}),
        json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "nb_eval",
            "arguments": {"code": "c = sphere(0.4) | on(b) | mat(\"clear_glass\")", "reset": False}
        }}),
    ]) + "\n"
    rc, mcp_ms, mcp_out, mcp_err = run_timed([str(HB_BIN), "mcp"], stdin_data=mcp_reqs)
    assert rc == 0, f"mcp failed: {mcp_err}"
    mcp_lines = [json.loads(l) for l in mcp_out.strip().splitlines() if l.strip()]
    tools_json = json.dumps(mcp_lines[1]["result"]["tools"])
    schema_tok = approx_tokens(tools_json)
    eval_resp_content = mcp_lines[2]["result"]["content"]
    has_inline_png = any(c.get("type") == "image" for c in eval_resp_content)
    print(f"\n[MCP Server] 5-turn session in {mcp_ms:.1f}ms | {len(mcp_lines[1]['result']['tools'])} tools | schema≈{schema_tok} tokens | inline_png={has_inline_png}")
    results["mcp"] = {"tools": len(mcp_lines[1]["result"]["tools"]), "schema_approx_tokens": schema_tok, "five_turn_ms": round(mcp_ms, 2), "inline_png": has_inline_png}

    # Shut down background Blender daemon cleanly
    run_timed([str(HB_BIN), "blender", "shutdown"])

    summary_path = OUT_DIR / "benchmark_results.json"
    summary_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved benchmark report to {summary_path}")


if __name__ == "__main__":
    main()

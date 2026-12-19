"""Cycles half of the paired test. Invoked inside Blender, one process per shard."""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def orientation(direction, up=(0, 0, 1)):
    z = -Vector(direction).normalized()
    if abs(z.dot(up)) > .999:
        up = (0, 1, 0) if abs(z.y) < .9 else (1, 0, 0)
    x = Vector(up).cross(z).normalized()
    return Matrix((x, z.cross(x), z)).transposed().to_euler()


def surface(m, recipe):
    mat = bpy.data.materials.new("Surface")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    node = lambda name: tree.nodes.new("ShaderNode" + name)
    link = tree.links.new
    kind = recipe.get("node", "diffuse")
    color = m["base_color"] + [1]

    def lambert(rgb):
        bsdf = node("BsdfDiffuse")
        bsdf.inputs["Color"].default_value = rgb
        bsdf.inputs["Roughness"].default_value = 0.
        return bsdf

    def mix(a, b, weight):
        closure = node("MixShader")
        closure.inputs[0].default_value = weight
        link(a.outputs[0], closure.inputs[1])
        link(b.outputs[0], closure.inputs[2])
        return closure

    if kind == "mix":
        a, b = recipe["colors"]
        bsdf = mix(lambert(a+[1]), lambert(b+[1]), recipe["weight"])
    elif kind == "diffuse":
        bsdf = lambert(color)
    elif kind == "glass":
        bsdf = node("BsdfGlass")
        bsdf.distribution = "MULTI_GGX"
        bsdf.inputs["Color"].default_value = color
        bsdf.inputs["IOR"].default_value = m["ior"]
        bsdf.inputs["Roughness"].default_value = m["roughness"]
    elif kind == "emitter":
        bsdf = node("Emission")
        bsdf.inputs["Color"].default_value = m["emission"] + [1]
        bsdf.inputs["Strength"].default_value = m["emission_strength"]
    elif kind in ("principled", "metal", "coat", "transmission", "sss"):
        bsdf = node("BsdfPrincipled")
        for socket, value in (("Base Color", color), ("Roughness", m["roughness"]),
                              ("IOR", m["ior"]), ("Metallic", m["metallic"]),
                              ("Transmission Weight", m["transmission"]),
                              ("Coat Weight", m["clearcoat"]),
                              ("Coat Roughness", m.get("clearcoat_roughness", .03))):
            bsdf.inputs[socket].default_value = value
        if kind == "sss":
            bsdf.subsurface_method = "RANDOM_WALK_LEGACY"
            bsdf.inputs["Subsurface Radius"].default_value = (1., .2, .1)
            bsdf.inputs["Subsurface Anisotropy"].default_value = 0.
            bsdf.inputs["Subsurface Weight"].default_value = recipe["sss"]
            bsdf.inputs["Subsurface Scale"].default_value = recipe["scale"]
    else:
        raise ValueError(kind)
    if m["alpha"] < 1:
        bsdf = mix(node("BsdfTransparent"), bsdf, m["alpha"])
    link(bsdf.outputs[0], node("OutputMaterial").inputs["Surface"])
    return mat


def setup(s, v):
    def add(data):
        obj = bpy.data.objects.new(data.name, data)
        s.collection.objects.link(obj)
        return obj

    # Convert *all* lengths to metres, including aperture (Blender's lens is in mm).
    unit = v["metres"]
    world = v["world"]
    s.world = bpy.data.worlds.new("World")
    s.world.use_nodes = True
    tree = s.world.node_tree
    bg = tree.nodes.get("Background")
    bg.inputs[0].default_value = world["bg_color"] + [1]
    bg.inputs[1].default_value = world["strength"]
    if world.get("hdri_path"):
        # The source map is at most 32 × 16. Only the table used to
        # propose light directions changes, never the radiance texture.
        if v.get("map_resolution"):
            s.world.cycles.sampling_method = 'MANUAL'
            s.world.cycles.sample_map_resolution = v["map_resolution"]
            if s.world.cycles.sample_map_resolution != v["map_resolution"]:
                raise RuntimeError("world sampling table resolution rejected")
        env = tree.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(world["hdri_path"], check_existing=False)
        env.image.colorspace_settings.name = 'Non-Color'
        env.interpolation = 'Linear'
        mapping = tree.nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value[2] = math.radians(world["hdri_rotation_deg"])
        uv = tree.nodes.new("ShaderNodeTexCoord")
        tree.links.new(uv.outputs["Generated"], mapping.inputs[0])
        tree.links.new(mapping.outputs[0], env.inputs[0])
        tree.links.new(env.outputs[0], bg.inputs[0])
    if world.get("fog_density", 0):
        volume = tree.nodes.new("ShaderNodeVolumeScatter")
        volume.inputs["Color"].default_value = world["fog_color"] + [1]
        volume.inputs["Density"].default_value = world["fog_density"] / unit
        volume.inputs["Anisotropy"].default_value = world["fog_anisotropy"]
        out = next(n for n in tree.nodes if n.type == 'OUTPUT_WORLD')
        tree.links.new(volume.outputs[0], out.inputs["Volume"])
    for name, item in v["objects"].items():
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([Vector(p)*unit for p in item["vertices"]], [], item["faces"])
        mesh.update()
        mesh.materials.append(surface(item["material"], item))
        add(mesh)
    for item in v["lights"]:
        q = item["kind"]
        kind = q["type"]
        light = bpy.data.lights.new(item["id"], kind.upper())
        obj = add(light)
        if hasattr(light, "normalize"):
            light.normalize = True
        light.color = item["color"]
        light.energy = item["energy"] * (1 if kind == "sun" else unit**2)
        if kind == "sun":
            light.angle = math.radians(q["angle_deg"])
            obj.rotation_euler = orientation(q["direction"])
        else:
            obj.location = Vector(q["position"]) * unit
            if kind == "point":
                light.use_soft_falloff = True
                light.shadow_soft_size = q["radius"] * unit
            elif kind == "area":
                light.shape = "RECTANGLE"
                light.size, light.size_y = [x*unit for x in q["size"]]
                light.spread = math.pi
                obj.rotation_euler = orientation(Vector(q["target"]) - Vector(q["position"]))
            else:
                raise ValueError(kind)
    c = v["camera"]
    cam = bpy.data.cameras.new("Camera")
    cam.clip_start = .0001
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width, cam.lens = c["sensor_width_mm"], c["lens_mm"]
    if c.get("dof_fstop"):
        cam.dof.use_dof = True
        cam.dof.aperture_fstop = c["dof_fstop"]
        cam.dof.focus_distance = c["dof_focus_dist"] * unit
    s.camera = add(cam)
    s.camera.location = Vector(c["position"]) * unit
    s.camera.rotation_euler = orientation(Vector(c["target"])-Vector(c["position"]), c["up"])


def main(path):
    job = json.loads(path.read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    s.cycles.device = 'CPU'
    s.render.threads_mode, s.render.threads = 'FIXED', 5
    s.render.resolution_percentage = 100
    im = s.render.image_settings
    im.file_format, im.color_depth, im.color_mode = 'OPEN_EXR', '32', 'RGB'
    im.exr_codec = 'NONE'
    dest = path.parent / "film.exr"
    s.render.filepath = str(dest)
    manifest = {}
    previous = None
    for name, v in job["cases"].items():
        key = v["frame_id"]
        if key != previous:
            s.world = None
            bpy.data.batch_remove(list(bpy.data.objects))
            bpy.data.orphans_purge(do_recursive=True)
            setup(s, v)
            previous = key
        settings = dict(job["cycles"], samples=v["spp"], seed=v["seed"])
        for k, value in settings.items():
            setattr(s.cycles, k, value)
        actual = {k:getattr(s.cycles, k) for k in settings}
        s.render.resolution_x, s.render.resolution_y = v["w"], v["h"]
        if actual != settings or s.cycles.device != "CPU":
            raise RuntimeError((settings, actual))
        dest.unlink(missing_ok=True)
        if bpy.ops.render.render(write_still=True) != {'FINISHED'}:
            raise RuntimeError(name)
        buf = bpy.data.images.load(str(dest), check_existing=False)
        a = np.array(buf.pixels[:], np.float32).reshape(v["h"], v["w"], 4)[::-1,:,:3]
        bpy.data.images.remove(buf)
        a.astype('<f4').tofile(path.with_name(name+'.f32'))
        manifest[name] = dict(blender=bpy.app.version_string, device=s.cycles.device, settings=actual,
                              map_resolution=s.world.cycles.sample_map_resolution if
                              s.world.cycles.sampling_method == "MANUAL" else None)
    path.with_name('actual.json').write_text(json.dumps(manifest))


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--")+1]))

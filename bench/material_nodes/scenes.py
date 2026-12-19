"""Blender fixtures. No renderer output or precomputed shading enters capture."""

import json
import os
import runpy
import sys
import time
from pathlib import Path

import bpy
import numpy as np

TINT = (0.72, 0.22, 0.065, 1.0)
BLUE = (0.035, 0.22, 0.65, 1.0)
CASES = """Simple Subsurface Sheen Coat CoatTint ThinFilm Anisotropic SpecularTint EmissionP Alpha
Diffuse Glossy Glass Refraction Translucent Transparent Emission MixShader AddShader
Noise Voronoi Wave Magic Gradient Brick Checker WhiteNoise
ImageUV ImageBox ImageNonColor ImageAlpha Mapping TextureCoordinate ColorRamp Math VectorMath
MixColor SeparateXYZ CombineXYZ SeparateColor CombineColor Bump NormalMap Fresnel LayerWeight Geometry Attribute ObjectInfo
DiffuseRoughness RoughDiffuse RandomWalk Skin ThinWall TransmissionP ThinGlass""".split()


def material(name, obj):
    mat = bpy.data.materials.new("Material_" + name)
    mat.use_nodes = True
    obj.data.materials.append(mat)
    nt = mat.node_tree
    nt.nodes.clear()

    def connect(s, v):
        if isinstance(v, bpy.types.NodeSocket):
            nt.links.new(v, s)
        else:
            s.default_value = v

    def node(kind, **inputs):
        n = nt.nodes.new("ShaderNode" + kind)
        for key, val in inputs.items():
            connect(n.inputs[key.replace("_", " ")], val)
        return n

    p = node("BsdfPrincipled", Base_Color=TINT, Roughness=0.36)
    shader = p
    params = {
        "Subsurface": {"Subsurface Weight": 0.85, "Subsurface Scale": 0.25},
        "Sheen": {"Sheen Weight": 0.94, "Sheen Tint": (0.25, 0.55, 1, 1), "Sheen Roughness": 0.45},
        "Coat": {"Coat Weight": 0.9, "Coat Roughness": 0.23, "Coat IOR": 1.65},
        "CoatTint": {"Coat Weight": 0.87, "Coat Roughness": 0.25, "Coat Tint": (0.23, 0.74, 0.8, 1)},
        "ThinFilm": {"Thin Film Thickness": 410.0, "Thin Film IOR": 1.9, "Roughness": 0.24},
        "Anisotropic": {"Anisotropic": 0.84, "Anisotropic Rotation": 0.16, "Metallic": 0.91},
        "SpecularTint": {"Specular Tint": (0.09, 0.45, 0.96, 1), "Specular IOR Level": 0.85},
        "EmissionP": {"Emission Color": BLUE, "Emission Strength": 0.6},
        "Alpha": {"Alpha": 0.42},
        "DiffuseRoughness": {"Diffuse Roughness": 0.72},
        "RandomWalk": {"Subsurface Scale": 0.12, "Subsurface Anisotropy": 0.25},
        "Skin": {"Subsurface Weight": 0.8, "Subsurface Scale": 0.19, "Subsurface IOR": 1.37},
        "ThinWall": {"Thin Wall": True, "Subsurface Weight": 0.8, "Subsurface Anisotropy": 0.15},
        "ThinGlass": {"Thin Wall": True, "Transmission Weight": 0.86, "Roughness": 0.29},
        "TransmissionP": {"Transmission Weight": 0.85, "Specular Tint": (0.2, 0.9, 0.6, 1)},
    }
    if name == "Subsurface":
        p.subsurface_method = "RANDOM_WALK_LEGACY"
    if name == "RandomWalk":
        p.subsurface_method = "RANDOM_WALK"
        w = node("Value")
        w.outputs[0].default_value = 0.75
        connect(p.inputs["Subsurface Weight"], w.outputs[0])
    if name == "Skin":
        p.subsurface_method = "RANDOM_WALK_SKIN"
    if name in params:
        for k, v in params[name].items():
            connect(p.inputs[k], v)
    elif name in ("Glossy", "Diffuse", "Glass", "Refraction", "Translucent", "Transparent"):
        shader = node(
            "Bsdf" + ("Anisotropic" if name == "Glossy" else name),
            Color=(0.87, 0.61, 0.35, 1) if name in ("Glass", "Refraction", "Transparent") else TINT,
        )
        if name in ("Glass", "Glossy", "Refraction"):
            if name == "Refraction":
                shader.distribution = "GGX"
            connect(shader.inputs["Roughness"], 0.32 if name == "Glossy" else 0.19)
    elif name == "RoughDiffuse":
        shader = node("BsdfDiffuse", Color=TINT, Roughness=0.7)
    elif name == "Emission":
        shader = node("Emission", Color=BLUE, Strength=1.8)
    elif name in ("MixShader", "AddShader"):
        shader = node(name)
        if name == "MixShader":
            connect(shader.inputs[0], 0.38)
        connect(shader.inputs[-2], node("BsdfDiffuse", Color=TINT).outputs[0])
        connect(shader.inputs[-1], node("BsdfAnisotropic", Color=BLUE, Roughness=0.32).outputs[0])
    elif name != "Simple":
        tex = node("TexCoord")
        xyz = tex.outputs["Generated"]
        uv = tex.outputs["UV"]
        value = None
        if name in ("Noise", "Voronoi", "Wave", "Magic", "Gradient", "Brick", "Checker", "WhiteNoise"):
            if name == "WhiteNoise":
                grid = node("VectorMath", Vector=xyz)
                grid.operation = "SCALE"
                connect(grid.inputs["Scale"], 9.0)
                floor = node("VectorMath", Vector=grid.outputs[0])
                floor.operation = "FLOOR"
                xyz = floor.outputs[0]
            t = node("Tex" + name, Vector=xyz)
            if name == "Gradient":
                t.gradient_type = "DIAGONAL"
            if name in ("Checker", "Brick"):
                connect(t.inputs["Color1"], TINT)
                connect(t.inputs["Color2"], BLUE)
            if name == "Wave":
                connect(t.inputs["Distortion"], 2.0)
                connect(t.inputs["Scale"], 1.45)
            value = t.outputs["Distance" if name == "Voronoi" else "Color"]
        elif name.startswith("Image"):
            t = node("TexImage", Vector=xyz if name == "ImageBox" else uv)
            if name == "ImageBox":
                t.projection = "BOX"
                t.projection_blend = 0.25
            path = str(Path(__file__).with_name("pattern.png"))
            t.image = bpy.data.images.load(path)
            t.image.colorspace_settings.name = "Non-Color" if name == "ImageNonColor" else "sRGB"
            value = t.outputs["Color"]
            if name == "ImageAlpha":
                connect(p.inputs["Alpha"], t.outputs["Alpha"])
        elif name == "Mapping":
            value = node(
                "Mapping", Vector=xyz, Location=(0.1, 0.1, 0), Rotation=(0, 0.5, 0.24), Scale=(0.8, 1.1, 0.7)
            ).outputs[0]
        elif name == "TextureCoordinate":
            value = xyz
        elif name == "ColorRamp":
            ramp = node("ValToRGB")
            connect(ramp.inputs[0], node("TexGradient", Vector=xyz).outputs[1])
            ramp.color_ramp.elements[0].color = TINT
            ramp.color_ramp.elements[1].color = BLUE
            ramp.color_ramp.elements.new(0.55).color = (0.17, 0.8, 0.48, 1.0)
            value = ramp.outputs[0]
        elif name == "Math":
            t = node("Math")
            t.operation = "POWER"
            connect(t.inputs[0], node("SeparateXYZ", Vector=xyz).outputs[0])
            connect(t.inputs[1], 2.2)
            value = t.outputs[0]
        elif name == "VectorMath":
            t = node("VectorMath", Vector=xyz)
            t.operation = "CROSS_PRODUCT"
            connect(t.inputs[1], (0.6, -0.8, 0.42))
            value = t.outputs[0]
        elif name == "MixColor":
            t = node("Mix")
            t.data_type = "RGBA"
            t.blend_type = "MULTIPLY"
            for s, v in zip([s for s in t.inputs if s.enabled], [0.75, xyz, TINT], strict=True):
                connect(s, v)
            value = next(s for s in t.outputs if s.enabled)
        elif name.startswith("Separate"):
            value = node(name, **({"Vector": xyz} if name.endswith("XYZ") else {"Color": xyz})).outputs[2]
        elif name.startswith("Combine"):
            t = node(name)
            for s, v in zip(t.inputs[:3], [0.9, node("SeparateXYZ", Vector=xyz).outputs[0], 0.13]):
                connect(s, v)
            value = t.outputs[0]
        elif name == "Bump":
            h = node("TexNoise", Vector=xyz, Scale=3.0).outputs[0]
            connect(p.inputs["Normal"], node("Bump", Height=h, Strength=0.64, Distance=0.12).outputs[0])
        elif name == "NormalMap":
            connect(
                p.inputs["Normal"], node("NormalMap", Color=(0.64, 0.39, 0.97, 1), Strength=0.8).outputs[0]
            )
        elif name == "Fresnel":
            value = node("Fresnel", IOR=1.64).outputs[0]
        elif name == "LayerWeight":
            value = node("LayerWeight", Blend=0.36).outputs["Facing"]
        elif name == "Geometry":
            value = node("NewGeometry").outputs["Normal"]
        elif name == "Attribute":
            a = obj.data.color_attributes.new(name="swatch", type="FLOAT_COLOR", domain="POINT")
            for v, c in zip(obj.data.vertices, a.data):
                c.color = (*(0.5 + x * 0.48 for x in v.co), 1.0)
            attr = node("Attribute")
            attr.attribute_name = "swatch"
            value = attr.outputs["Color"]
        elif name == "ObjectInfo":
            obj.color = (0.19, 0.62, 0.4, 1.0)
            value = node("ObjectInfo").outputs["Color"]
        else:
            raise ValueError(name)
        if value is not None:
            connect(p.inputs["Base Color"], value)
    node("OutputMaterial", Surface=shader.outputs[0])


def setup(name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x = sc.render.resolution_y = 128
    sc.render.resolution_percentage = 100
    sc.cycles.max_bounces = 8
    sc.cycles.blur_glossy = 0.0
    sc.cycles.sample_clamp_indirect = 0.0
    sc.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
    sc.cycles.filter_width = 1.5
    sc.world = bpy.data.worlds.new("World")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes.get("Background").inputs[0].default_value = (0.12, 0.155, 0.20, 1)
    bpy.ops.object.camera_add(location=(2.55, -4.6, 1.82))
    sc.camera = bpy.context.object
    sc.camera.rotation_euler = (-sc.camera.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera.data.lens = 81
    for loc, size, power, col in [
        ((-2, -3, 4), 3.25, 340, (1.0, 0.91, 0.85)),
        ((2, 2, 1.2), 2.0, 170, (0.64, 0.83, 1.0)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=loc)
        ob = bpy.context.object
        ob.rotation_euler = (-ob.location).to_track_quat("-Z", "Y").to_euler()
        ob.data.shape = "SQUARE"
        ob.data.size = size
        ob.data.energy = power
        ob.data.color = col
    bpy.ops.mesh.primitive_uv_sphere_add(segments=80, ring_count=48)
    ball = bpy.context.object
    for face in ball.data.polygons:
        face.use_smooth = True
    material(name, ball)
    return sc


def references(sc, out, spp, size, seeds=(42, 83)):
    r = sc.render
    r.engine = "CYCLES"
    r.resolution_x = round(size * r.resolution_x / r.resolution_y)
    r.resolution_y = size
    r.resolution_percentage = 100
    r.use_border = r.use_compositing = r.use_sequencer = r.film_transparent = False
    r.dither_intensity = 0
    # Blender 5 retains movie-only formats on scenes saved for FFmpeg.
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    r.image_settings.color_mode = "RGBA"
    c = sc.cycles
    c.device = "CPU"
    c.samples = spp
    # Classroom's SceneAction keys cycles.seed to 1 at frame 1. Keep geometry
    # animation intact, but do not let the evaluated graph overwrite our seed.
    if sc.animation_data and sc.animation_data.action:
        for layer in sc.animation_data.action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        if curve.data_path == "cycles.seed":
                            curve.mute = True
    c.use_denoising = c.use_adaptive_sampling = c.use_animated_seed = False
    c.time_limit = 0
    for layer in sc.view_layers:
        layer.samples = 0
    enabled = [layer.name for layer in sc.view_layers if layer.use]
    if not enabled:
        raise RuntimeError("no enabled view layer")
    elapsed = []
    for seed in seeds:
        c.seed = seed
        path = out / "ref.exr"
        r.filepath = str(path)
        timed = os.environ.get("NB_UNTIMED_CPU") != "1"
        if timed:
            start = time.perf_counter()
        try:
            for name in enabled[1:]:
                sc.view_layers[name].use = False
            bpy.ops.render.render(write_still=True, layer=enabled[0])
        finally:
            for name in enabled[1:]:
                sc.view_layers[name].use = True
        if timed:
            elapsed.append(time.perf_counter() - start)
        assert c.seed == seed and c.samples == spp
        im = bpy.data.images.load(str(path), check_existing=False)
        data = np.empty(im.size[1] * im.size[0] * 4, np.float32)
        im.pixels.foreach_get(data)
        rgb = data.reshape(im.size[1], im.size[0], 4)[::-1, :, :3]
        assert np.isfinite(rgb).all() and np.max(rgb) > 0
        np.save(out / f"cycles{seed}.npy", rgb)
        bpy.data.images.remove(im)
        path.unlink()
    (out / "reference.json").write_text(
        json.dumps(
            dict(
                spp=spp,
                seeds=list(seeds),
                version=bpy.app.version_string,
                device=c.device,
                seconds=elapsed,
                view_layer=enabled[0],
            )
        )
    )


def capture(out, size):
    for module in ("config", "materials", "portal"):
        sys.modules.pop(module, None)
    sys.argv = ["blender", "--", json.dumps(dict(out=str(out), height=int(size)))]
    os.environ["NB_BENCH_LAUNCH_NS"] = str(time.time_ns())
    original = bpy.context.scene
    if hasattr(original.render.image_settings, "media_type"):
        original.render.image_settings.media_type = "IMAGE"
    engine = original.render.engine
    try:
        state = runpy.run_path(str(Path(__file__).resolve().parents[1] / "production/capture.py"))
    finally:
        if bpy.context.scene != original:
            bpy.context.window.scene = original
        original.render.engine = engine
    bpy.utils.unregister_class(state["Capture"])


if __name__ == "__main__":
    mode, root, count, size, *names = sys.argv[sys.argv.index("--") + 1 :]
    for name in names or CASES:
        out = Path(root).resolve() / name
        out.mkdir(exist_ok=True, parents=True)
        sc = bpy.context.scene if name == "Monster" else setup(name)
        print("CASE", name, flush=True)
        if mode == "ref":
            references(sc, out, int(count), int(size))
        else:
            capture(out, size)

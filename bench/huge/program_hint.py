"""Predict the pipeline from unmodified Blender datablocks, before render evaluation.

This hint never supplies materials, textures or geometry to the renderer. It
only permits an earlier Metal compile. The authoritative evaluated graph
must generate exactly the same source and entry points before use.
"""

import json
import time

import numpy as np


def materials(scene):
    slots = {}
    curves = False
    separate = False
    for obj in scene.objects:
        if obj.hide_render:
            continue
        if obj.type == "LIGHT":
            separate |= obj.visible_diffuse != obj.visible_glossy
        for system in obj.particle_systems:
            settings = system.settings
            if settings.type == "HAIR" and settings.render_type == "PATH":
                curves = True
                mat = obj.material_slots[settings.material - 1].material
                slots[mat.name_full] = mat
        if obj.type != "MESH" or not obj.data.polygons:
            continue
        indices = obj.data.attributes.get("material_index")
        used = [0]
        if indices is not None:
            values = np.empty(len(indices.data), dtype=np.int32)
            indices.data.foreach_get("value", values)
            used = np.unique(values)
        for index in used:
            mat = obj.material_slots[int(index)].material
            slots[mat.name_full] = mat
    return slots, curves, separate


def publish(scene, compiler, target, out):
    """Use a private compiler and image namespace. No pixels are exported."""
    from material_pool import layout_hint, packed

    formats = {}

    class Preview(compiler):
        instanced = True

        def image_layout(self, im):
            key = im.as_pointer()
            if key not in formats:
                header = layout_hint(packed(im))
                if header is None:
                    raise ValueError("no packed header for program preview")
                formats[key] = header[1]
            return formats[key]

        def store_image(self, *args):
            pass

    slots, curves, separate = materials(scene)
    if not slots:
        raise ValueError("no original material slots")
    programs = []
    images = {}
    for name, material in slots.items():
        c = Preview(out, images)
        data = c.compile(target(material), material)
        data.update(channels=c.channels, name=name)
        programs.append(data)
    cy = scene.cycles
    hint = {
        "inputs": {
            "depth": cy.max_bounces,
            "radius": cy.filter_width,
            "w": scene.render.resolution_x,
            "h": scene.render.resolution_y,
            "round": curves,
            "separate_channels": separate and not cy.use_light_tree,
        },
        "programs": programs,
    }
    text = json.dumps(hint, allow_nan=False)
    pending = out / "preview.tmp"
    pending.write_text(text)
    pending.replace(out / "programs.json")
    return time.perf_counter()

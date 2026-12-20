"""Render a one-factor Cycles control from an unmodified official .blend.

Run a new Blender process for each condition with auto-execution disabled.
The controls diagnose the direction and scale of a change. They never
replace either of the two original acceptance references.
"""

import json
import os
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes import references


def edit(scene, case):
    lamps = [o for o in scene.objects if o.type == "LIGHT"]
    if case == "base":
        return
    if case == "bar-world":
        for ray in ("diffuse", "glossy", "transmission", "scatter"):
            setattr(scene.world.cycles_visibility, ray, True)
    elif case in ("bar-area", "bar-nospot", "bar-nopoint"):
        kind = case.partition("-")[2].removeprefix("no").upper()
        for lamp in lamps:
            if lamp.data.type == kind:
                lamp.hide_render = True
    elif case == "bar-fog":
        scene.objects["ENV-Fog.001"].hide_render = True
    elif case in ("bar-lights", "bar-glossy", "bar-smooth", "bar-linear"):
        if not lamps:
            raise ValueError("expected interior lights")
        for obj in lamps:
            if case == "bar-lights":
                obj.hide_render = True
            elif case == "bar-glossy":
                obj.visible_glossy = True
            elif tree := obj.data.node_tree:
                for node in tree.nodes:
                    if node.type != "LIGHT_FALLOFF":
                        continue
                    if case == "bar-smooth":
                        node.inputs["Smooth"].default_value = 0
                    else:
                        for link in list(node.outputs["Linear"].links):
                            tree.links.new(node.outputs["Quadratic"], link.to_socket)
    elif case == "clock-noblur":
        scene.cycles.blur_glossy = 0
    elif case == "clock-sampleoff":
        scene.world.cycles.sampling_method = "NONE"
    elif case == "clock-ggx":
        for node in bpy.data.materials["wallClock_Glass"].node_tree.nodes:
            if node.type == "BSDF_GLASS":
                node.distribution = "GGX"
    elif case == "clock-shadow":
        scene.objects["glass"].visible_shadow = True
    elif case in ("clock-bare", "clock-white", "clock-barewhite"):
        if "white" in case:
            tree = scene.world.node_tree
            color = tree.nodes["Background"].inputs[0]
            tree.links.remove(color.links[0])
            color.default_value = (1, 1, 1, 1)
        if "bare" in case:
            scene.objects["glass"].hide_render = True
    elif case in ("monk-cards", "monk-trees", "monk-shadow"):
        if case != "monk-trees":
            for name in ("sky-3535393_1920", "sky-3535393_1920.001"):
                scene.objects[name].visible_shadow = True
        if case != "monk-cards":
            scene.objects["treeline"].visible_shadow = True
    elif case == "monk-sky":
        scene.world.node_tree.nodes["Sky Texture"].sun_disc = False
    elif case == "bmw-ggx":
        for node in bpy.data.materials["CarShellNew"].node_tree.nodes:
            if node.type == "BSDF_GLOSSY":
                node.distribution = "GGX"
    elif case == "bmw-emit":
        scene.objects["Light"].visible_camera = True
    else:
        raise ValueError(case)


if __name__ == "__main__":
    folder, case, spp = sys.argv[sys.argv.index("--") + 1 :]
    root = Path(folder).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any((root / name).exists() for name in ("cycles42.npy", "reference.json", "scene.json")):
        raise ValueError("use a fresh output folder for controls")
    sc = bpy.context.scene
    edit(sc, case)
    os.environ["NB_UNTIMED_CPU"] = "1"
    references(sc, root, int(spp), 128, (42,))
    info = dict(scene=sc.name, frame=sc.frame_current, condition=case, seed=42, spp=int(spp))
    (root / "control.json").write_text(json.dumps(info, indent=2))

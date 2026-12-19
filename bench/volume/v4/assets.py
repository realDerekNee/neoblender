"""Export the four single-frame studies from the same IR as the reference renders."""

import sys
from pathlib import Path
import json, os, zipfile

names = ("rose_feet", "crescent", "lantern", "kite")


def export(folder):
    import bpy
    import numpy as np

    sys.path.insert(0, str(Path.cwd()))
    from neoblender_bridge.compiler import compile_scene

    folder = folder.resolve()
    os.environ["NB_VOLUME_CACHE"] = str(folder.parent / "density")
    for name in names:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        data = json.loads((folder.parent / f"{name}.json").read_text())
        compile_scene(data)
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.render.resolution_x = 1920
        scene.render.resolution_y = 1080
        scene.render.resolution_percentage = 100
        scene.render.dither_intensity = 0
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = "//" + name + "-"
        scene.cycles.use_denoising = False
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.samples = 256
        for lamp in bpy.data.lights:
            if lamp.type == "SPOT":
                lamp.shadow_soft_size = 0
        bpy.data.texts.load(str(folder / (name + ".nb")), internal=True)
        dst = folder / (name + ".blend")
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(dst), relative_remap=True, compress=True)
        bpy.ops.wm.open_mainfile(filepath=str(dst))
        sc = bpy.context.scene
        assert sc.render.engine == "CYCLES" and sc.cycles.samples == 256
        assert sc.view_settings.view_transform == "AgX"
        assert sc.cycles.volume_bounces == data["environment"]["volume_bounces"]
        np.testing.assert_allclose(sc.camera.location, data["cameras"][0]["position"], atol=1e-5)
        for light in data["lights"]:
            lamp = sc.objects[light["id"]].data
            np.testing.assert_allclose(lamp.energy, light["energy"], rtol=1e-5)
            if lamp.type == "SPOT":
                assert lamp.shadow_soft_size == 0
        domains = [o for o in sc.objects if o.name.startswith("Fog domain")]
        assert len(domains) == 2 and all(m.type == "MESH" and len(m.data.polygons) > 12 for m in domains)
        assert all(m.data.materials[0].use_nodes for m in domains)
        print("Verified", name, flush=True)


def package(out):
    from capture import film, base
    from lease import root, run, blender
    import shutil

    folder = base / "export/Glass-Studies"
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        scene = root / "hero" / n
        assert (scene / (n + ".nb")).read_bytes() == (film / n / "035.nb").read_bytes()
        shutil.copyfile(film / n / "035.nb", folder / (n + ".nb"))
        shutil.copyfile(scene / "scene.json", folder.parent / (n + ".json"))
    result = run(
        [
            blender,
            "-b",
            "--factory-startup",
            "-t",
            2,
            "--python-exit-code",
            1,
            "--python",
            __file__,
            "--",
            folder,
        ],
        base / "export.log",
    )
    for name in names:
        assert "Verified " + name in result
    archive(out, folder)


def archive(out, folder):
    (folder / "README.txt").write_text(
        "NeoBlender  ·  玻璃与体积光  /  第四轮\n\n"
        "rose_feet    切面瓶与粉色液体\ncrescent     凹形玻璃折面\n"
        "lantern      九棱玻璃灯，预先锁定的盲测场景\nkite         混合透射菱形晶体，补充挑战\n\n"
        "每组包括 NeoBlender .nb 源码和 Blender 5.3 的单帧 .blend 工程。\n"
        "工程已内嵌对应脚本，使用 1920 × 1080、AgX 和 Cycles。工程预设 256 spp，未开启降噪和自适应。\n"
        "报告里的参考图使用 8 组 256 spp，在线性空间取平均后统一转为 AgX。\n"
        "玻璃或液体网格改形后，请用 .nb 重新编译体积边界，Blender 内的体积网格不会自动随表面形变。\n"
        "复现实验请使用 explore/volume-light 的 bench/volume/v4 说明。\n"
    )
    with zipfile.ZipFile(out / "Glass-Studies.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.iterdir()):
            if p.suffix in (".nb", ".blend", ".txt"):
                z.write(p, p.relative_to(folder.parent))
    with zipfile.ZipFile(out / "Glass-Studies.zip") as z:
        assert z.testzip() is None and len(z.namelist()) == 9
    print("Verified", names)


if __name__ == "__main__":
    (export if "--" in sys.argv else package)(Path(sys.argv[-1]))

"""Capture frame changes for the Spring take. Called by a persistent Blender."""

import hashlib
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spring_take import SCARF, STEPS, advance, rig, state


def array(items, field, width, dtype=np.float32):
    values = np.empty((len(items), width), dtype=dtype)
    items.foreach_get(field, values.ravel())
    return values


def patch(obj, graph, shape):
    mesh = obj.data
    mat = graph["materials"][shape["mat"]]
    tris = mesh.loop_triangles
    if (
        len(tris) != shape["count"]
        or len(mesh.materials) != 1
        or mat.get("node_attr") is not None
    ):
        raise ValueError("topology, slots or tangent stream require a recapture")
    idx = array(tris, "loops", 3, np.int32).ravel()
    vertices = array(mesh.loops, "vertex_index", 1, np.int32).ravel()[idx]
    xyz = array(mesh.vertices, "co", 3)[vertices]
    n = array(mesh.corner_normals, "vector", 3)[idx]
    layer = next(layer for layer in mesh.uv_layers if layer.active_render)
    uv = array(layer.data, "uv", 2)[idx]
    values = [np.column_stack((xyz, n, uv)).ravel()]
    for kind, name in mat["channels"]:
        if kind != "uv":
            raise ValueError("only UV side channels supported on edited meshes")
        rgba = np.zeros((len(idx), 4), np.float32)
        rgba[:, :2] = array(mesh.uv_layers[name].data, "uv", 2)[idx]
        rgba[:, 3] = 1
        values.append(rgba.ravel())
    return np.concatenate(values).astype("<f4")


def main():
    source, out = map(Path, sys.argv[-2:])
    scene = bpy.context.scene
    control, scarf = rig(scene)
    # This clip has exactly two animated transforms. Give Blender a small
    # dependency graph containing the *same actions*, without an instance
    # payload. The source mesh/armature graph remains live for the edit.
    # Compare every packet with a full graph export before benchmarking.
    members = control.instance_collection.objects
    source_scene = scene
    if "--controls" in sys.argv:
        track = bpy.data.scenes.new("Autumn actions")
        camera = scene.camera.copy()
        control = control.copy()
        if camera.constraints or camera.parent or control.constraints or control.parent:
            raise ValueError("dependent controls require the full graph")
        control.instance_type = "NONE"
        control.instance_collection = None
        track.collection.objects.link(camera)
        track.collection.objects.link(control)
        track.camera = camera
        scene = track
    graph = json.loads((source / "native.json").read_text())
    if graph["frame"] != source_scene.frame_current or (source / "delta.json").exists():
        raise ValueError("requires original snapshot")
    instances = np.fromfile(source / "instances.bin", "<f4").reshape(-1, 16)
    names = {o.name for o in members}
    names.update(ps.settings.name for o in members for ps in o.particle_systems)
    group = [i for i, s in enumerate(graph["assets"]) if s["name"] in names]
    if len(group) != 18 or {graph["assets"][i]["name"] for i in group} != names - {
        "GEO_autumn_body.hair"
    }:
        raise ValueError(("character binding changed", names, group))
    (asset,) = [i for i in group if graph["assets"][i]["name"] == SCARF]
    shape = graph["assets"][asset]
    placements = {}
    for i in group:
        (k,) = np.flatnonzero(instances[:, 12] == i)
        placements[int(k)] = np.vstack(
            (instances[k, :12].reshape(4, 3).T, [0, 0, 0, 1])
        )
    rows = []
    for step, frame in enumerate(STEPS):
        start = time.perf_counter()
        if step == len(STEPS) - 1 and scene != source_scene:
            # The cage has no animation in this clip. Dirty only the mesh,
            # then verify the result against full evaluation at this frame.
            advance(source_scene, scarf, step)
        else:
            advance(scene, scarf, step)
        if scene != source_scene:
            with bpy.context.temp_override(
                scene=scene, view_layer=scene.view_layers[0]
            ):
                dg = bpy.context.evaluated_depsgraph_get()
                c = scene.camera.evaluated_get(dg)
                root = control.evaluated_get(dg)
                pose = state(scene, root, c)
        else:
            c = scene.camera
            pose = state(scene, control)
        evaluated = time.perf_counter()
        x = c.matrix_world.normalized()
        d = -x.col[2].xyz
        dof = c.data.dof
        focus = (
            abs((dof.focus_object.matrix_world.translation - x.translation).dot(d))
            if dof.focus_object
            else dof.focus_distance
        )
        camera = [
            [*x.translation, c.data.clip_start],
            [*d, focus],
            [*x.col[0].xyz, graph["camera"][2][3]],
            [*x.col[1].xyz, c.data.clip_end],
        ]
        if step == 0 and not np.allclose(
            camera, graph["camera"][:4], rtol=0, atol=1e-6
        ):
            raise ValueError("camera changed")
        motion = np.asarray(pose["character"])
        transforms = (
            {k: (motion @ m)[:3].T.ravel().tolist() for k, m in placements.items()}
            if 0 < step < len(STEPS) - 1
            else {}
        )
        meshes = []
        if step in (0, len(STEPS) - 1):
            data = patch(
                scarf.evaluated_get(bpy.context.evaluated_depsgraph_get()), graph, shape
            )
            if not step:
                count = 3 * shape["count"]
                expected = np.concatenate(
                    [
                        np.fromfile(source / f, "<f4", count=size, offset=4 * base)
                        for f, size, base in [
                            ("corners.bin", 8 * count, 8 * shape["base"]),
                            (
                                "channels.bin",
                                len(data) - 8 * count,
                                4 * shape["channel"],
                            ),
                        ]
                    ]
                )
                if not np.array_equal(data, expected):
                    raise ValueError(
                        (
                            "mesh mismatch",
                            float(np.abs(data - expected).max()),
                            int(np.sum(data != expected)),
                        )
                    )
            else:
                if not np.isfinite(data).all() or np.array_equal(data, expected):
                    raise ValueError("missing edit")
                data.tofile(out / f"{step}-{asset}.bin")
                meshes.append(asset)
        packet = {"camera": camera, "placements": transforms, "meshes": meshes}
        (out / f"{step}.json").write_text(json.dumps(packet, allow_nan=False))
        elapsed = time.perf_counter() - start
        rows.append(
            dict(
                step=step,
                frame=frame,
                pose=pose,
                evaluation_ms=1000 * (evaluated - start),
                ms=elapsed * 1000,
                moved=len(transforms),
                meshes=meshes,
                **(
                    {
                        "changed": int(
                            np.sum(
                                np.any(
                                    data[: 8 * count].reshape(-1, 8)[:, :3]
                                    != expected[: 8 * count].reshape(-1, 8)[:, :3],
                                    axis=1,
                                )
                            )
                        ),
                        "sha": hashlib.sha256(data).hexdigest(),
                    }
                    if meshes
                    else {}
                ),
            )
        )
    print(
        "RESULT",
        json.dumps({"rows": rows, "assets": group, "controls": scene != source_scene}),
        flush=True,
    )


main()

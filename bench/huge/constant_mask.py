"""Constant folding for a fixed evaluated compositor, scoped to one render.

Do not persist masks across frames or files. Let Blender run the actual
nodes with the project's precision, resolution and compositing device.
"""

import time


def source(socket):
    return socket.links[0].from_node if len(socket.links) == 1 else None


def invariant(blur):
    if blur.bl_idname != "CompositorNodeBlur" or blur.mute:
        return False
    mask = source(blur.inputs["Image"])
    size = source(blur.inputs["Size"])
    return (
        mask is not None
        and mask.bl_idname == "CompositorNodeEllipseMask"
        and not mask.mute
        and not any(s.is_linked for s in mask.inputs)
        and size is not None
        and size.bl_idname == "CompositorNodeRelativeToPixel"
        and not size.mute
        and source(size.inputs["Image"]) == mask
        and not any(s.is_linked and s.name != "Image" for s in size.inputs)
        and not any(
            s.is_linked and s.name not in ("Size", "Image") for s in blur.inputs
        )
        and not blur.inputs["Extend Bounds"].default_value
        and blur.outputs["Image"].is_linked
    )


def prepare(bpy, scene, tree, directory):
    start = time.perf_counter()
    report = {"saved": [], "zero_factors": 0}

    def animated(g):
        a = g.animation_data
        return a and (a.action or a.drivers or a.nla_tracks)

    render = scene.render
    if animated(tree):
        return dict(report, skipped="animated compositor")
    if render.use_border and (
        render.border_min_x != 0
        or render.border_min_y != 0
        or render.border_max_x != 1
        or render.border_max_y != 1
    ):
        return dict(report, skipped="render region")
    for group in list(tree.nodes):
        if group.type != "GROUP" or group.mute:
            continue
        inner = group.node_tree
        if inner is None or animated(inner):
            continue
        if any(n.type in ("OUTPUT_FILE", "R_LAYERS") for n in inner.nodes):
            continue
        if not any(invariant(n) for n in inner.nodes):
            continue
        if inner.users != 1:
            inner = inner.copy()
            group.node_tree = inner
        # Screen(A,B,0) does not depend on B. Keep the operation, including
        # the original floating-point rounding and any result clamp.
        for node in list(inner.nodes):
            if not (
                node.bl_idname == "ShaderNodeMix"
                and not node.mute
                and node.data_type == "RGBA"
                and node.blend_type == "SCREEN"
            ):
                continue
            factor = next(
                (s for s in node.inputs if s.enabled and s.name == "Factor"), None
            )
            rhs = next((s for s in node.inputs if s.enabled and s.name == "B"), None)
            if factor is None or rhs is None or not rhs.is_linked:
                continue
            src = source(factor)
            if src is None or src.type != "GROUP_INPUT" or src.mute:
                continue
            socket = next(
                (
                    s
                    for s in group.inputs
                    if s.identifier == factor.links[0].from_socket.identifier
                ),
                None,
            )
            if socket is None or socket.is_linked or socket.default_value != 0.0:
                continue
            inner.links.remove(rhs.links[0])
            rhs.default_value = (0, 0, 0, 1)
            report["zero_factors"] += 1

        for blur in list(inner.nodes):
            if not invariant(blur):
                continue
            taps = [l.to_socket for l in blur.outputs["Image"].links]
            # Render just this closed subgraph on a copy, never evaluating
            # an upstream dynamic image or feeding back a previous render.
            copy = inner.copy()
            outputs = [
                n for n in copy.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output
            ]
            if len(outputs) != 1 or outputs[0].inputs[0].type != "RGBA":
                bpy.data.node_groups.remove(copy)
                continue
            copy.links.new(copy.nodes[blur.name].outputs["Image"], outputs[0].inputs[0])
            settings = scene.render.image_settings
            previous = (settings.file_format, settings.color_depth, settings.exr_codec)
            path = directory / f"static-{len(report['saved'])}.exr"
            if path.exists():
                raise FileExistsError(path)
            try:
                scene.compositing_node_group = copy
                if bpy.ops.render.render() != {"FINISHED"}:
                    raise RuntimeError("constant mask evaluation failed")
                settings.file_format = "OPEN_EXR"
                settings.color_depth = "32"
                settings.exr_codec = "NONE"
                bpy.data.images["Render Result"].save_render(str(path), scene=scene)
            finally:
                settings.file_format, settings.color_depth, settings.exr_codec = (
                    previous
                )
                scene.compositing_node_group = tree
                bpy.data.node_groups.remove(copy)
            image = bpy.data.images.load(str(path), check_existing=False)
            if tuple(image.size) != (
                scene.render.resolution_x,
                scene.render.resolution_y,
            ):
                raise ValueError("constant mask size")
            node = inner.nodes.new("CompositorNodeImage")
            node.image = image
            for tap in taps:
                inner.links.new(node.outputs["Image"], tap)
            report["saved"].append([inner.name, blur.name, len(taps)])
            inner.update_tag()
    report["ms"] = (time.perf_counter() - start) * 1000
    return report

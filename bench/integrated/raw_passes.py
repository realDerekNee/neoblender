"""Keep the meaning of connected Noisy Image sockets when rendering an unfiltered film.

Works on the freshly loaded, in-memory graph only. It does not enable denoising,
change a node parameter, run a compositor or write a Blender project.
"""


def bind(scene, reference):
    if scene.cycles.use_denoising is not (not reference):
        raise ValueError("wrong scene denoiser for compositor")
    tree = scene.compositing_node_group
    if not scene.render.use_compositing or tree is None:
        return []
    targets = []
    for link in tree.links:
        node = link.from_node
        if node.type != "R_LAYERS" or link.from_socket.name != "Noisy Image" or link.is_muted:
            continue
        if node.scene and node.scene != scene:
            raise ValueError("external Noisy Image scene")
        layer = scene.view_layers[node.layer]
        if not layer.use:
            raise ValueError("inactive Noisy Image layer")
        targets.append((node, link.to_socket))
    if targets:
        for layer in scene.view_layers:
            if layer.use:
                layer.update_render_passes()
    for node, dst in targets:
        output = node.outputs["Image" if reference else "Noisy Image"]
        if not output.enabled or output.is_unavailable:
            raise ValueError("required compositor film unavailable")
        if reference:
            # Cycles has no denoiser: Combined (Image) is already the raw color.
            # A disabled Noisy Image link otherwise reads the consumer's default.
            if dst.is_multi_input:
                raise ValueError("cannot change compositor input ordering")
            tree.links.new(output, dst)
    return targets


def receipt(targets, reference):
    rows = []
    for node, dst in targets:
        output = node.outputs["Image" if reference else "Noisy Image"]
        if not output.enabled or output.is_unavailable or not any(
                link.from_socket == output and not link.is_muted and link.is_valid for link in dst.links):
            raise ValueError("lost effective unfiltered compositor input")
        rows.append([node.name, node.layer, dst.node.name, dst.identifier])
    # Same semantic consumers on both arms. The actual source is checked above.
    return sorted(rows)

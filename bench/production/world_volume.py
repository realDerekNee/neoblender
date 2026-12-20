"""Extract untextured Cycles World volume coefficients for the path tracer."""

import math


def output(tree):
    if tree:
        selected = [n for n in tree.nodes if n.type == "OUTPUT_WORLD" and n.is_active_output]
        for target in ("CYCLES", "ALL"):
            for node in selected:
                if node.target == target:
                    return node
    return None


def scatter(tree):
    """Return None for a disconnected volume. Reject unsupported graphs explicitly."""
    end = output(tree)
    if end is None or end.mute:
        return None
    socket = end.inputs.get("Volume")
    if not socket or not socket.is_linked:
        return None
    seen = set()
    while True:
        links = [edge for edge in socket.links if edge.is_valid and not edge.is_muted]
        if not links:
            return None
        if len(links) != 1:
            raise ValueError("ambiguous world volume input")
        n = links[0].from_node
        if n.type != "REROUTE":
            break
        key = n.as_pointer() if hasattr(n, "as_pointer") else id(n)
        if key in seen:
            raise ValueError("cyclic world volume reroute")
        seen.add(key)
        socket = n.inputs[0]
    if n.type != "VOLUME_SCATTER" or n.mute:
        raise ValueError("unsupported world volume " + n.type)
    phase = getattr(n, "phase", "HENYEY_GREENSTEIN")
    if phase != "HENYEY_GREENSTEIN":
        raise ValueError("unsupported world phase " + phase)
    inputs = [n.inputs[name] for name in ("Color", "Density", "Anisotropy")]
    if any(s.is_linked for s in inputs):
        raise ValueError("varying world volume coefficients")
    color, density, g = [s.default_value for s in inputs]
    rgb = [float(x) for x in color[:3]]
    if not all(math.isfinite(x) for x in [density, g, *rgb]) or abs(g) > 0.95:
        raise ValueError("unsupported world scattering coefficients")
    return dict(density=max(0.0, density), color=[max(0.0, x) for x in rgb], anisotropy=g)

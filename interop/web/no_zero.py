"""Colours with a channel at 0, for the light bakes.

Cycles gives a surface's light as what it returns over its colour. Where a channel of the colour is 0 there is nothing
to divide, and it fills in the mean of the other two: the orange hearts of Barcelona Pavilion's lilies had blue light
under a sun without any blue. Smoothing then spread it to the petals and to the stone of the pool, which came out pink.
A hundredth instead of 0 returns next to no light and makes the division right.
"""
LEAST = 0.01


def raised(colour):
    """`colour` with no channel under LEAST, or None if it needs nothing (black stays black: it returns no light)."""
    rgb = [float(v) for v in colour[:3]]
    if max(rgb) < 0.05 or min(rgb) >= LEAST:
        return None
    return [max(v, LEAST) for v in rgb] + [float(v) for v in colour[3:]]


class NoZero:
    """Raises them in the materials' colour sockets and ramps until restore()."""

    def __init__(self, mats):
        self.undo, done = [], set()
        stack = [m.node_tree for m in mats if m and m.node_tree]
        while stack:
            nt = stack.pop()
            if nt.session_uid in done:
                continue
            done.add(nt.session_uid)
            for n in nt.nodes:
                if n.bl_idname == "ShaderNodeGroup" and n.node_tree:
                    stack.append(n.node_tree)
                for s in n.inputs:
                    if s.type == "RGBA" and not s.is_linked:
                        self.raise_(s, "default_value")
                if n.bl_idname == "ShaderNodeRGB":
                    self.raise_(n.outputs[0], "default_value")
                if n.bl_idname == "ShaderNodeValToRGB":
                    for e in n.color_ramp.elements:
                        self.raise_(e, "color")

    def raise_(self, at, name):
        was = tuple(getattr(at, name))
        new = raised(was)
        if new:
            setattr(at, name, new)
            self.undo.append((at, name, was))

    def restore(self):
        for at, name, was in reversed(self.undo):
            setattr(at, name, was)
        self.undo = []

"""Ray visibility for parts joined into one bake proxy (tests: blender -b --factory-startup -P test_rays.py).

An object can be switched off for shadows or for bounced light, as the window panes of Italian Flat, Lynxsdesign and
Classroom are so that daylight comes in. Joined with the others it lost that, and glass casts a shadow in Cycles. While
light is baked, a per-part attribute tells such parts' materials which rays to let through.
"""
RAYS = (("visible_shadow", "Is Shadow Ray"), ("visible_diffuse", "Is Diffuse Ray"),
        ("visible_transmission", "Is Transmission Ray"))


def unseen(obj):
    """Which of RAYS don't see the object, as the attribute's three numbers."""
    return tuple(float(not getattr(obj, k)) for k, _ in RAYS)


class Unseen:
    """The materials transparent to the rays that `attribute` names on their part."""

    def __init__(self, mats, attribute):
        self.saved = []
        for m in mats:
            nt = m.node_tree if m.use_nodes else None
            outs = [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"] if nt else []
            out = next((n for n in outs if n.is_active_output), outs[0] if outs else None)
            if out is None or not out.inputs["Surface"].links:
                continue
            old = out.inputs["Surface"].links[0].from_socket
            made = [nt.nodes.new(k) for k in ("ShaderNodeAttribute", "ShaderNodeLightPath", "ShaderNodeCombineXYZ",
                                              "ShaderNodeVectorMath", "ShaderNodeBsdfTransparent",
                                              "ShaderNodeMixShader")]
            part, path, ray, dot, clear, mix = made
            part.attribute_name, dot.operation = attribute, "DOT_PRODUCT"
            for (_, name), i in zip(RAYS, ray.inputs):
                nt.links.new(path.outputs[name], i)
            nt.links.new(part.outputs["Vector"], dot.inputs[0])
            nt.links.new(ray.outputs[0], dot.inputs[1])
            nt.links.new(dot.outputs["Value"], mix.inputs[0])
            nt.links.new(old, mix.inputs[1])
            nt.links.new(clear.outputs[0], mix.inputs[2])
            nt.links.new(mix.outputs[0], out.inputs["Surface"])
            self.saved.append((nt, out, old, made))

    def restore(self):
        for nt, out, old, made in self.saved:
            nt.links.new(old, out.inputs["Surface"])
            for n in made:
                nt.nodes.remove(n)

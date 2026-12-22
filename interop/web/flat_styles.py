"""Hand-graded looks made for EEVEE, in a form Cycles can bake.

Such materials light a white Diffuse, read the result as a colour (Shader to RGB), grade it through a ramp and plug the
colour into the output. Cycles has no Shader to RGB, and the converter took the colour for a surface to be lit again:
Red Autumn Forest's flat trees came out as brown cloth, Gaku grey.

- `explicit_emission`: a colour linked to a shader socket is an emission of strength 1; say so with a node.
- `Unlit`: while light is baked, the graded materials are plain diffuse (white to measure the light that falls on them,
  black so that they don't glow onto the others, as in EEVEE), keeping what is see-through see-through.
- `Lit`: while colours are baked, Shader to RGB reads the light measured for its texel, times its Diffuse's colour.
- `for_eevee`: the output EEVEE reads, and faces seen from behind left out where the material says so. Cycles ignores
  that switch, and drawn outlines are a black shell around each part of which only the far side shows: Gaku's walls
  came out black inside theirs.
"""
CULL = "nb_cull"  # the Transparent BSDF for_eevee adds: it is no transparency of the material's own


def trees(mat):
    """The material's node tree and those of the groups in it, each once."""
    seen, stack = [], [mat.node_tree] if mat and mat.use_nodes and mat.node_tree else []
    while stack:
        nt = stack.pop()
        if nt in seen:
            continue
        seen.append(nt)
        stack += [n.node_tree for n in nt.nodes if n.bl_idname == "ShaderNodeGroup" and n.node_tree]
    return seen


def reads_shader(mat):
    return any(n.bl_idname == "ShaderNodeShaderToRGB" for nt in trees(mat) for n in nt.nodes)


def explicit_emission(mat):
    """How many colours plugged into shader sockets got an Emission in between."""
    made = 0
    for nt in trees(mat):
        for n in list(nt.nodes):
            for i in n.inputs:
                if i.type != "SHADER" or not i.links or i.links[0].from_socket.type == "SHADER":
                    continue
                e = nt.nodes.new("ShaderNodeEmission")
                e.inputs["Strength"].default_value = 1.0
                nt.links.new(i.links[0].from_socket, e.inputs["Color"])
                nt.links.new(e.outputs["Emission"], i)
                made += 1
    return made


def for_eevee(mat):
    """The material as EEVEE reads it. True when its back faces are left out."""
    nt = mat.node_tree if mat.use_nodes else None
    out = nt.get_output_node("EEVEE") if nt else None
    if out is None:
        return False
    for n in [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial" and n != out]:
        nt.nodes.remove(n)
    out.target, out.is_active_output = "ALL", True
    if not mat.use_backface_culling or not out.inputs["Surface"].links:
        return False
    old = out.inputs["Surface"].links[0].from_socket
    geo, clear, mix = (nt.nodes.new(k) for k in ("ShaderNodeNewGeometry", "ShaderNodeBsdfTransparent",
                                                 "ShaderNodeMixShader"))
    clear.name = CULL
    back = geo.outputs["Backfacing"]
    if not mat.use_backface_culling_shadow:  # such a face still casts its shadow
        ray, less = nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeMath")
        less.operation, less.use_clamp = "SUBTRACT", True
        nt.links.new(back, less.inputs[0])
        nt.links.new(ray.outputs["Is Shadow Ray"], less.inputs[1])
        back = less.outputs[0]
    nt.links.new(back, mix.inputs[0])
    nt.links.new(old, mix.inputs[1])
    nt.links.new(clear.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return True


def _measured(node):
    """The BSDF a Shader to RGB node reads, else None."""
    return node.inputs[0].links[0].from_node if node.inputs[0].links else None


class Unlit:
    """The graded materials as a diffuse of one grey `value`, see-through where they were."""

    def __init__(self, mats, value):
        self.saved = []
        for m in mats:
            nt = m.node_tree
            outs = [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
            out = next((n for n in outs if n.is_active_output), outs[0] if outs else None)
            if out is None or not out.inputs["Surface"].links:
                continue
            made = []
            # The normal the material is lit with (a Normal node holds it still: an evenly lit meadow).
            normal = None
            for n in nt.nodes:
                b = _measured(n) if n.bl_idname == "ShaderNodeShaderToRGB" else None
                if b is not None and "Normal" in b.inputs and b.inputs["Normal"].links:
                    normal = b.inputs["Normal"].links[0].from_socket
                    break

            def mirror(node, depth=0):
                k = node.bl_idname if node is not None else ""
                if k == "ShaderNodeBsdfTransparent":
                    return node.outputs[0]
                if k in ("ShaderNodeMixShader", "ShaderNodeAddShader") and depth < 32:
                    mix = nt.nodes.new(k)
                    made.append(mix)
                    if k == "ShaderNodeMixShader":
                        f = node.inputs[0]
                        if f.links:
                            nt.links.new(f.links[0].from_socket, mix.inputs[0])
                        else:
                            mix.inputs[0].default_value = f.default_value
                    for a, b in zip([i for i in node.inputs if i.type == "SHADER"],
                                    [i for i in mix.inputs if i.type == "SHADER"]):
                        nt.links.new(mirror(a.links[0].from_node if a.links else None, depth + 1), b)
                    return mix.outputs[0]
                d = nt.nodes.new("ShaderNodeBsdfDiffuse")
                made.append(d)
                d.inputs["Color"].default_value = (value, value, value, 1)
                if normal is not None:
                    nt.links.new(normal, d.inputs["Normal"])
                return d.outputs[0]

            old = out.inputs["Surface"].links[0].from_socket
            nt.links.new(mirror(old.node), out.inputs["Surface"])
            self.saved.append((nt, out, old, made))

    def restore(self):
        for nt, out, old, made in self.saved:
            nt.links.new(old, out.inputs["Surface"])
            for n in made:
                nt.nodes.remove(n)


class Lit:
    """Shader to RGB answers with `image` (the light on each texel, read through the atlas UVs) times the colour of the
    Diffuse it reads."""

    def __init__(self, mats, image, uv):
        self.saved, done = [], set()
        for m in mats:
            for nt in trees(m):
                if nt.as_pointer() in done:
                    continue
                done.add(nt.as_pointer())
                for n in [n for n in nt.nodes if n.bl_idname == "ShaderNodeShaderToRGB"]:
                    made = [nt.nodes.new(k) for k in ("ShaderNodeUVMap", "ShaderNodeTexImage", "ShaderNodeMix")]
                    u, tex, mul = made
                    u.uv_map = uv
                    tex.image, tex.interpolation = image, "Closest"
                    nt.links.new(u.outputs[0], tex.inputs["Vector"])
                    mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
                    mul.inputs[0].default_value = 1.0
                    nt.links.new(tex.outputs["Color"], mul.inputs[6])
                    b = _measured(n)
                    c = None if b is None else b.inputs.get("Color") or b.inputs.get("Base Color")
                    if c is not None and c.links:
                        nt.links.new(c.links[0].from_socket, mul.inputs[7])
                    else:
                        mul.inputs[7].default_value = tuple(c.default_value) if c is not None else (0.8, 0.8, 0.8, 1)
                    targets = [l.to_socket for l in n.outputs["Color"].links]
                    for t in targets:
                        nt.links.new(mul.outputs[2], t)
                    self.saved.append((nt, n.outputs["Color"], targets, made))

    def restore(self):
        for nt, o, targets, made in self.saved:
            for t in targets:
                nt.links.new(o, t)
            for n in made:
                nt.nodes.remove(n)

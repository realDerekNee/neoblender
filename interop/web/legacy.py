"""Older shader trees as one Principled BSDF, so the converter's bakes read their colours and textures.

Scenes from Blender 2.7x–2.8x build materials from Diffuse, Glossy, Glass and friends joined by Mix and Add
shaders. The material bakes route Principled inputs (Base Color, Roughness, Metallic, ...) into an emission
shader; without a Principled they fell back to a node's unlinked default and baked flat white. `modernize`
replaces the closure tree under the material output with a single Principled whose inputs follow the old
nodes: links are kept, Mix Shader factors become Mix nodes per input, Add shaders add colours. A Transparent side
has no colour of its own and only lowers the alpha; an Emission side has no surface and only gives light.

The same goes for two or more Principleds mixed together (a cloth of two halves): the converter reads one, so
the others' colours were lost. A single Principled, with Transparent or Emission mixed in, keeps the converter's
existing handling.
"""

# What each older closure stands for in Principled terms.
LEGACY = {
    "ShaderNodeBsdfDiffuse": "diffuse",
    "ShaderNodeBsdfTranslucent": "diffuse",
    "ShaderNodeBsdfSheen": "diffuse",
    "ShaderNodeBsdfVelvet": "diffuse",
    "ShaderNodeBsdfToon": "diffuse",
    "ShaderNodeBsdfHair": "diffuse",
    "ShaderNodeBsdfHairPrincipled": "diffuse",
    "ShaderNodeBsdfGlossy": "glossy",
    "ShaderNodeBsdfAnisotropic": "glossy",
    "ShaderNodeBsdfMetallic": "glossy",
    "ShaderNodeBsdfGlass": "glass",
    "ShaderNodeBsdfRefraction": "glass",
    "ShaderNodeSubsurfaceScattering": "sss",
}
# Closures the converter already handles next to a Principled; they only join in when a tree is modernized.
EXTRA = {
    "ShaderNodeBsdfTransparent": "transparent",
    "ShaderNodeEmission": "emission",
    "ShaderNodeHoldout": "black",
    "ShaderNodeBsdfRayPortal": "transparent",
}
# The Principled inputs carried through, with their socket type.
CARRIED = [
    ("Base Color", "RGBA"),
    ("Roughness", "FLOAT"),
    ("Metallic", "FLOAT"),
    ("Transmission Weight", "FLOAT"),
    ("Alpha", "FLOAT"),
    ("Emission Color", "RGBA"),
    ("Emission Strength", "FLOAT"),
    ("Subsurface Weight", "FLOAT"),
    ("Specular IOR Level", "FLOAT"),
    ("IOR", "FLOAT"),
    ("Coat Weight", "FLOAT"),
]


def _surface(mat):
    if not (mat and mat.use_nodes and mat.node_tree):
        return None, None
    outs = [n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    act = [n for n in outs if n.is_active_output] or outs
    if not act or not act[0].inputs["Surface"].links:
        return None, None
    return act[0], act[0].inputs["Surface"].links[0].from_node


def _closures(node, seen=None):
    seen = set() if seen is None else seen
    if node is None or node.name in seen:
        return seen
    seen.add(node.name)
    for i in node.inputs:
        if i.type == "SHADER":
            for link in i.links:
                _closures(link.from_node, seen)
    return seen


def needs_modernizing(mat):
    out, src = _surface(mat)
    if src is None:
        return False
    kinds = [mat.node_tree.nodes[n].bl_idname for n in _closures(src)]
    return any(k in LEGACY for k in kinds) or kinds.count("ShaderNodeBsdfPrincipled") > 1


def _value(sock, kind):
    v = sock.default_value
    if kind == "RGBA":
        return tuple(v)[:4] if hasattr(v, "__len__") else (v, v, v, 1.0)
    return float(v[0] if hasattr(v, "__len__") else v)


def _feed(nt, src, dst, kind):
    """Connect `dst` to what feeds socket `src` (its link, else its value)."""
    if src.links:
        nt.links.new(src.links[0].from_socket, dst)
    elif kind == "RGBA" and dst.type == "VALUE":
        c = _value(src, "RGBA")
        dst.default_value = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    elif kind == "FLOAT" and dst.type == "RGBA":
        f = _value(src, "FLOAT")
        dst.default_value = (f, f, f, 1.0)
    else:
        dst.default_value = _value(src, kind)


def _specular_only(node):
    """A Glossy/Anisotropic layer that adds a highlight rather than a metal: white or grey colour, or a texture
    (old files feed specular maps there). Saturated colours (gold, copper) stay metals. So does a material that is
    nothing but such layers (see modernize)."""
    c = node.inputs.get("Color")
    if c is None or c.links:
        return True
    r, g, b = tuple(c.default_value)[:3]
    return max(r, g, b) - min(r, g, b) < 0.1


class _Builder:
    def __init__(self, mat):
        self.mat = mat
        self.nt = mat.node_tree
        self.made = []
        # Principled nodes standing for a dielectric highlight layer: they add specular, not colour.
        self.spec = set()
        # Principled nodes standing for nothing but Transparent, and for nothing but Emission.
        self.clear = set()
        self.glow = set()

    def principled(self, **values):
        p = self.nt.nodes.new("ShaderNodeBsdfPrincipled")
        self.made.append(p)
        for k, v in values.items():
            p.inputs[k].default_value = v
        return p

    def blank(self):
        # An unconnected shader socket renders black and opaque.
        return self.principled(**{"Base Color": (0, 0, 0, 1), "Specular IOR Level": 0.0})

    def mix(self, kind, fac, a, b, blend="MIX"):
        """A Mix node of sockets a and b by socket/value fac; returns its result socket."""
        m = self.nt.nodes.new("ShaderNodeMix")
        self.made.append(m)
        m.data_type = "RGBA" if kind == "RGBA" else "FLOAT"
        if kind == "RGBA":
            m.blend_type = blend
            ia, ib, out = m.inputs[6], m.inputs[7], m.outputs[2]
        else:
            ia, ib, out = m.inputs[2], m.inputs[3], m.outputs[0]
        if fac is None:
            m.inputs[0].default_value = 1.0 if blend == "ADD" else 0.5
        elif isinstance(fac, float):
            m.inputs[0].default_value = fac
        elif fac.links:
            self.nt.links.new(fac.links[0].from_socket, m.inputs[0])
        else:
            m.inputs[0].default_value = float(fac.default_value)
        _feed(self.nt, a, ia, kind)
        _feed(self.nt, b, ib, kind)
        return out

    def carry(self, p, name, kind, fac, a, b, blend="MIX"):
        """Input `name` of p from sides a and b: by the Mix Shader factor (a socket), or added (None)."""
        sa, sb = a.inputs[name], b.inputs[name]
        if fac is not None and not (sa.links or sb.links or fac.links):
            f, va, vb = float(fac.default_value), _value(sa, kind), _value(sb, kind)
            p.inputs[name].default_value = (
                tuple(x + (y - x) * f for x, y in zip(va, vb)) if kind == "RGBA" else va + (vb - va) * f
            )
        else:
            self.nt.links.new(self.mix(kind, fac, sa, sb, blend), p.inputs[name])

    def bump(self, p, *sides):
        for s in sides:
            if s.inputs["Normal"].links:
                self.nt.links.new(s.inputs["Normal"].links[0].from_socket, p.inputs["Normal"])
                return

    def one_sided(self, p, fac, a, b):
        """A side without a surface of its own, mixed with or added to one that has it. True when p is done.

        Mixing in its stand-in's black, white or 0.5 changed what was there: Rain After Midnight's streaks (a tenth
        Emission and Glossy, the rest Transparent) lost their colour and nine tenths of their light."""
        if fac is not None and (a.name in self.clear) != (b.name in self.clear):
            what = b if a.name in self.clear else a
            for name, kind in CARRIED:
                if name != "Alpha":
                    _feed(self.nt, what.inputs[name], p.inputs[name], kind)
            self.carry(p, "Alpha", "FLOAT", fac, a, b)
        elif (a.name in self.glow) != (b.name in self.glow):
            light, what = (a, b) if a.name in self.glow else (b, a)
            lit = what.inputs["Emission Strength"]
            if what.name in self.clear or lit.links or lit.default_value > 0:
                return False
            for name, kind in CARRIED:
                if name == "Emission Color" or name == "Emission Strength" and fac is None:
                    _feed(self.nt, light.inputs[name], p.inputs[name], kind)
                elif name == "Emission Strength" or name == "Base Color" and fac is not None:
                    self.carry(p, name, kind, fac, a, b)
                else:
                    _feed(self.nt, what.inputs[name], p.inputs[name], kind)
        else:
            return False
        for group in (self.spec, self.glow):
            if what.name in group:
                group.add(p.name)
        self.bump(p, what)
        return True

    def collapse(self, node, depth=0):
        """A Principled standing for the closure tree under `node`, or None where it can't say (groups, volumes)."""
        if node is None:
            return self.blank()
        if depth > 32:
            return None
        k = node.bl_idname
        if k == "ShaderNodeBsdfPrincipled":
            return node
        if k in ("ShaderNodeMixShader", "ShaderNodeAddShader"):
            ins = [i for i in node.inputs if i.type == "SHADER"]
            subs = [self.collapse(i.links[0].from_node if i.links else None, depth + 1) for i in ins]
            if any(s is None for s in subs):
                return None
            a, b = subs
            p = self.principled()
            add = k == "ShaderNodeAddShader"
            fac = None if add else node.inputs[0]
            if self.one_sided(p, fac, a, b):
                return p
            # Diffuse + a highlight layer (the classic old material): colour and metalness come from the diffuse
            # side, roughness from the highlight; mixing a white "metal" in turned wood grey.
            sa_spec, sb_spec = a.name in self.spec, b.name in self.spec
            if sa_spec != sb_spec:
                base, gloss = (b, a) if sa_spec else (a, b)
                for name, kind in CARRIED:
                    src = gloss if name == "Roughness" else base
                    _feed(self.nt, src.inputs[name], p.inputs[name], kind)
                p.inputs["Specular IOR Level"].default_value = 0.5
                self.bump(p, base, gloss)
                return p
            for group in (self.spec, self.clear, self.glow):
                if a.name in group and b.name in group:
                    group.add(p.name)
            for name, kind in CARRIED:
                self.carry(p, name, kind, fac, a, b,
                           "ADD" if add and name in ("Base Color", "Emission Color") else "MIX")
            self.bump(p, a, b)
            return p
        kind = LEGACY.get(k) or EXTRA.get(k)
        if kind is None:
            return None
        p = self.principled()
        ins = node.inputs
        if "Color" in ins and kind not in ("emission", "transparent", "black"):
            _feed(self.nt, ins["Color"], p.inputs["Base Color"], "RGBA")
        if "Roughness" in ins:
            _feed(self.nt, ins["Roughness"], p.inputs["Roughness"], "FLOAT")
        if "Normal" in ins and ins["Normal"].links:
            self.nt.links.new(ins["Normal"].links[0].from_socket, p.inputs["Normal"])
        if kind == "diffuse":
            p.inputs["Specular IOR Level"].default_value = 0.0
            if "Roughness" not in ins or k == "ShaderNodeBsdfDiffuse":
                p.inputs["Roughness"].default_value = 1.0
        elif kind == "glossy":
            if _specular_only(node):
                p.inputs["Metallic"].default_value = 0.0
                p.inputs["Specular IOR Level"].default_value = 0.5
                self.spec.add(p.name)
            else:
                p.inputs["Metallic"].default_value = 1.0
        elif kind == "glass":
            p.inputs["Transmission Weight"].default_value = 1.0
            if "IOR" in ins:
                _feed(self.nt, ins["IOR"], p.inputs["IOR"], "FLOAT")
        elif kind == "sss":
            p.inputs["Subsurface Weight"].default_value = 1.0
        elif kind == "transparent":
            self.clear.add(p.name)
            p.inputs["Alpha"].default_value = 0.0
            p.inputs["Base Color"].default_value = (0, 0, 0, 1)
        elif kind == "emission":
            self.glow.add(p.name)
            p.inputs["Base Color"].default_value = (0, 0, 0, 1)
            p.inputs["Specular IOR Level"].default_value = 0.0
            _feed(self.nt, ins["Color"], p.inputs["Emission Color"], "RGBA")
            _feed(self.nt, ins["Strength"], p.inputs["Emission Strength"], "FLOAT")
        elif kind == "black":
            p.inputs["Base Color"].default_value = (0, 0, 0, 1)
            p.inputs["Specular IOR Level"].default_value = 0.0
        return p


def modernize(mat):
    """Replace an older closure tree with one Principled BSDF. True when the material changed."""
    if not needs_modernizing(mat):
        return False
    out, src = _surface(mat)
    b = _Builder(mat)
    p = b.collapse(src)
    if p is None or p is src:
        for n in b.made:
            b.nt.nodes.remove(n)
        return False
    if p.name in b.spec:
        # Nothing under the highlight layers: the Glossy is the whole material (chrome, brass, a mirror).
        for link in list(p.inputs["Metallic"].links):
            b.nt.links.remove(link)
        p.inputs["Metallic"].default_value = 1.0
    b.nt.links.new(p.outputs["BSDF"], out.inputs["Surface"])
    return True

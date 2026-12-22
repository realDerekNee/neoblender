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
- `take_off_shell`: such a shell as an object of its own, so that what is in it can be seen to be an open sheet.
- `Occlusion`: Ambient Occlusion nodes answer with what was measured without those shells, which Cycles' occlusion rays
  always hit: a centimetre off every wall, they put it all in the darkest corner (Gaku's white walls came out blue).
  And at EEVEE's strength: it looks for what is in the way in the picture only, thin as paper, so little more than
  creases darken. At Cycles' the leaves and the paving joints were a deep blue.
"""
from bpy.types import NodeSocket

DARK = ("ShaderNodeEmission", "ShaderNodeBsdfTransparent", "ShaderNodeHoldout")  # closures no lamp lights
SCREEN_AO = 0.15  # EEVEE's occlusion next to Cycles', by least squares over Gaku's frame (0.91 on average, not 0.44)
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

    def less(a, b):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation, n.use_clamp = "SUBTRACT", True
        nt.links.new(a, n.inputs[0])
        nt.links.new(b, n.inputs[1])
        return n.outputs[0]

    shadow, back = nt.nodes.new("ShaderNodeLightPath").outputs["Is Shadow Ray"], geo.outputs["Backfacing"]
    gone = less(back, shadow)  # without a switch of their own for shadows, such faces still cast them
    if mat.use_backface_culling_shadow:
        # A shadow ray runs from the surface to the lamp: the side it meets is the one the lamp doesn't see.
        either = nt.nodes.new("ShaderNodeMath")
        nt.links.new(gone, either.inputs[0])
        nt.links.new(less(shadow, back), either.inputs[1])
        gone = either.outputs[0]
    nt.links.new(gone, mix.inputs[0])
    nt.links.new(old, mix.inputs[1])
    nt.links.new(clear.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return True


def sky_light(scene, folder):
    """EEVEE's light from the world on a white surface, as a function of the normal: smooth, and blocked by nothing. In
    Cycles branches shade each other, and Red Autumn's leaves fell to the darkest steps of their ramps."""
    import os

    import bpy
    import numpy as np

    if scene.world is None:
        return None
    s, cam = bpy.data.scenes.new("nb_sky"), bpy.data.cameras.new("nb_sky")
    o = bpy.data.objects.new("nb_sky", cam)
    s.collection.objects.link(o)
    s.world, s.camera, s.render.engine = scene.world, o, "CYCLES"
    s.cycles.samples, s.cycles.use_denoising, s.render.film_transparent = 64, False, False
    cam.type, cam.panorama_type = "PANO", "EQUIRECTANGULAR"
    o.rotation_euler = (np.pi / 2, 0, -np.pi / 2)  # u = 0.5 looks along +X, Z up
    r = s.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = 64, 32, 100
    r.image_settings.file_format, r.filepath = "OPEN_EXR", os.path.join(folder, "_sky.exr")
    bpy.ops.render.render(write_still=True, scene=s.name)
    img = bpy.data.images.load(r.filepath)
    px = np.empty(64 * 32 * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    os.remove(r.filepath)
    bpy.data.images.remove(img)
    bpy.data.scenes.remove(s)
    bpy.data.objects.remove(o)
    px = px.reshape(32, 64, 4)[..., :3].astype(np.float64)
    up, turn = (np.arange(32) + 0.5) / 32 * np.pi - np.pi / 2, np.pi - (np.arange(64) + 0.5) / 64 * 2 * np.pi
    up, turn = np.meshgrid(up, turn, indexing="ij")
    ways = np.stack([np.cos(up) * np.cos(turn), np.cos(up) * np.sin(turn), np.sin(up)], axis=-1)
    share = np.cos(up)[..., None] / np.cos(up).sum()
    mean, lean = (px * share).sum((0, 1)), np.einsum("yxd,yxc->dc", ways * share, px)
    return lambda normals: np.maximum(mean + 2 * (normals @ lean), 0).astype(np.float32)


def _closures(node):
    """The BSDFs, emissions, ... a Shader to RGB node reads, through the mixes in between."""
    got, todo = [], [i.links[0].from_node for i in node.inputs[:1] if i.links]
    while todo and len(got) < 64:
        n = todo.pop()
        if n.bl_idname in ("ShaderNodeMixShader", "ShaderNodeAddShader"):
            todo += [i.links[0].from_node for i in n.inputs if i.type == "SHADER" and i.links]
        else:
            got.append(n)
    return got


def reads_back(mat):
    """Whether the material looks different on a face's back."""
    return any(n.bl_idname == "ShaderNodeNewGeometry" and n.outputs["Backfacing"].links
               for nt in trees(mat) for n in nt.nodes)


def take_off_shell(o, culled):
    """Takes the faces of the `culled` materials (names) off `o` as an object of their own, when the rest looks
    different on its back, and returns that. Gaku's parasol is a canvas in one mesh with its outline shell: the two
    together are closed, so the canvas wasn't seen to be a sheet that the film looks at from behind."""
    import bmesh

    names = [sl.material.name if sl.material else "" for sl in o.material_slots]
    used = {names[min(p.material_index, len(names) - 1)] for p in o.data.polygons} if names else set()
    if not used & culled or not used - culled or not any(
            reads_back(sl.material) for sl in o.material_slots if sl.material and sl.material.name in used - culled):
        return None
    if o.data.users > 1:
        o.data = o.data.copy()
    shell = o.copy()
    shell.data = o.data.copy()
    for c in o.users_collection:
        c.objects.link(shell)
    for ob in (o, shell):
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.delete(bm, context="FACES", geom=[
            f for f in bm.faces if (names[min(f.material_index, len(names) - 1)] in culled) != (ob == shell)])
        bm.to_mesh(ob.data)
        bm.free()
        for sl in ob.material_slots:
            if sl.link == "OBJECT":
                m, sl.link = sl.material, "DATA"
                sl.material = m
        kept = {min(p.material_index, len(names) - 1) for p in ob.data.polygons}
        for i in reversed(range(len(names))):
            if i not in kept:
                ob.data.materials.pop(index=i)
    return shell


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
            read = [c for n in nt.nodes if n.bl_idname == "ShaderNodeShaderToRGB" for c in _closures(n)
                    if c.bl_idname not in DARK]
            normal = next((c.inputs["Normal"].links[0].from_socket for c in read
                           if "Normal" in c.inputs and c.inputs["Normal"].links), None)
            # Gaku's parasol reads a Translucent: the sun on its other side.
            through = read and all(c.bl_idname == "ShaderNodeBsdfTranslucent" for c in read)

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
                d = nt.nodes.new("ShaderNodeBsdfTranslucent" if through else "ShaderNodeBsdfDiffuse")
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
    BSDF it reads, an emission with its own colour, and mixes of them mixed."""

    def __init__(self, mats, image, uv):
        self.saved, done = [], set()
        for m in mats:
            for nt in trees(m):
                if nt.as_pointer() in done:
                    continue
                done.add(nt.as_pointer())
                for n in [n for n in nt.nodes if n.bl_idname == "ShaderNodeShaderToRGB"]:
                    made = [nt.nodes.new(k) for k in ("ShaderNodeUVMap", "ShaderNodeTexImage")]
                    u, tex = made
                    u.uv_map = uv
                    tex.image, tex.interpolation = image, "Closest"
                    nt.links.new(u.outputs[0], tex.inputs["Vector"])

                    def blend(kind, factor, a, b):
                        """A Mix node's output; each of the three a socket or a value."""
                        mix = nt.nodes.new("ShaderNodeMix")
                        made.append(mix)
                        mix.data_type, mix.blend_type = "RGBA", kind
                        for i, x in ((0, factor), (6, a), (7, b)):
                            if isinstance(x, NodeSocket):
                                nt.links.new(x, mix.inputs[i])
                            else:
                                mix.inputs[i].default_value = x
                        return mix.outputs[2]

                    def held(i):
                        if i.links:
                            return i.links[0].from_socket
                        return tuple(i.default_value) if i.type == "RGBA" else i.default_value

                    def answer(node, depth=0):
                        k = node.bl_idname if node is not None else ""
                        if k in ("ShaderNodeMixShader", "ShaderNodeAddShader") and depth < 32:
                            a, b = (answer(i.links[0].from_node if i.links else None, depth + 1)
                                    for i in node.inputs if i.type == "SHADER")
                            return blend("MIX", held(node.inputs[0]), a, b) if k == "ShaderNodeMixShader" else \
                                blend("ADD", 1.0, a, b)
                        if k == "ShaderNodeEmission":
                            power = nt.nodes.new("ShaderNodeVectorMath")
                            made.append(power)
                            power.operation = "SCALE"
                            for i, x in ((power.inputs[0], held(node.inputs["Color"])),
                                         (power.inputs["Scale"], held(node.inputs["Strength"]))):
                                if isinstance(x, NodeSocket):
                                    nt.links.new(x, i)
                                else:
                                    i.default_value = x[:3] if isinstance(x, tuple) else x
                            return power.outputs[0]
                        if not k or k in DARK:
                            return (0.0, 0.0, 0.0, 1.0)
                        c = node.inputs.get("Color") or node.inputs.get("Base Color")
                        return blend("MULTIPLY", 1.0, tex.outputs["Color"], held(c) if c else (0.8, 0.8, 0.8, 1))

                    source = n.inputs[0].links[0].from_node if n.inputs[0].links else None
                    got = answer(source)
                    if not isinstance(got, NodeSocket):
                        got = blend("MIX", 0.0, got, got)
                    targets = [l.to_socket for l in n.outputs["Color"].links]
                    for t in targets:
                        nt.links.new(got, t)
                    self.saved.append((nt, n.outputs["Color"], targets, made))

    def restore(self):
        for nt, o, targets, made in self.saved:
            for t in targets:
                nt.links.new(o, t)
            for n in made:
                nt.nodes.remove(n)


def occlusion_nodes(mat):
    """The material's Ambient Occlusion nodes, when one measurement answers them all."""
    nodes = [n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeAmbientOcclusion"] if mat.use_nodes else []
    kinds = {(n.inside, n.only_local, n.inputs["Distance"].default_value) for n in nodes}
    linked = any(n.inputs[k].links for n in nodes for k in ("Distance", "Normal"))
    return nodes if len(kinds) == 1 and not linked else []


class Occlusion:
    """`show`: the materials glow with their nodes' occlusion, to be baked. `answer`: the nodes give what `image` holds
    (read through the atlas UVs) instead of asking the scene."""

    def __init__(self, mats):
        self.mats, self.saved = [m for m in mats if occlusion_nodes(m)], []

    def show(self):
        for m in self.mats:
            nt = m.node_tree
            outs = [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
            surface = next((n for n in outs if n.is_active_output), outs[0]).inputs["Surface"]
            glow, weak = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeMath")
            old = surface.links[0].from_socket if surface.links else None
            weak.operation = "MULTIPLY_ADD"
            weak.inputs[1].default_value, weak.inputs[2].default_value = SCREEN_AO, 1 - SCREEN_AO
            nt.links.new(occlusion_nodes(m)[0].outputs["AO"], weak.inputs[0])
            nt.links.new(weak.outputs[0], glow.inputs["Color"])
            nt.links.new(glow.outputs[0], surface)
            self.saved.append((nt, [(old, surface)] if old else [], [glow, weak]))

    def answer(self, image, uv):
        for m in self.mats:
            nt = m.node_tree
            u, tex = nt.nodes.new("ShaderNodeUVMap"), nt.nodes.new("ShaderNodeTexImage")
            u.uv_map, tex.image, tex.interpolation = uv, image, "Closest"
            nt.links.new(u.outputs[0], tex.inputs["Vector"])
            made, links = [u, tex], []
            for n in occlusion_nodes(m):
                mul = nt.nodes.new("ShaderNodeMix")
                made.append(mul)
                mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
                mul.inputs[0].default_value = 1.0
                nt.links.new(tex.outputs["Color"], mul.inputs[6])
                if n.inputs["Color"].links:
                    nt.links.new(n.inputs["Color"].links[0].from_socket, mul.inputs[7])
                else:
                    mul.inputs[7].default_value = tuple(n.inputs["Color"].default_value)
                for o, new in (("Color", mul.outputs[2]), ("AO", tex.outputs["Color"])):
                    for t in [l.to_socket for l in n.outputs[o].links]:
                        nt.links.new(new, t)
                        links.append((n.outputs[o], t))
            self.saved.append((nt, links, made))

    def restore(self):
        for nt, links, made in reversed(self.saved):
            for old, t in links:
                nt.links.new(old, t)
            for n in made:
                nt.nodes.remove(n)
        self.saved = []

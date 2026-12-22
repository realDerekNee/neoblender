"""Image textures with Box projection on parts joined into one mesh for the bakes (blend_to_web.py's CoordSwap).

Box projection picks a side by the surface normal in the object's own space. The joined mesh stands in the world, so a
rotated part had its pictures taken from the wrong side: the boards of Monster Under the Bed, modelled lying down and
turned upright, wore their wood as stripes. Here the three projections become three flat pictures, weighted as Cycles
does it (svm_node_tex_image_box) by the normal in the part's space.
"""
import bpy

GROUP = "nb_box"
AXES = ("nb_axis_x", "nb_axis_y", "nb_axis_z")  # the columns of a part's matrix, per vertex; a part left alone has 1


class Maths:
    """Math nodes written as calls; numbers and sockets are both welcome."""

    def __init__(self, nt):
        self.nt, self.made = nt, []

    def node(self, kind, *inputs, **props):
        n = self.nt.nodes.new("ShaderNode" + kind)
        self.made.append(n)
        for k, v in props.items():
            setattr(n, k, v)
        for i, v in zip((i for i in n.inputs if i.enabled), inputs):
            if isinstance(v, bpy.types.NodeSocket):
                self.nt.links.new(v, i)
            elif v is not None:
                i.default_value = v
        return n

    def __getattr__(self, op):
        return lambda *a: self.node("Math", *a, operation=op.upper()).outputs[0]

    def dot(self, a, b):
        return self.node("VectorMath", a, b, operation="DOT_PRODUCT").outputs["Value"]

    def pick(self, test, yes, no):
        """`yes` where `test` is 1, `no` where it is 0."""
        return self.add(self.multiply(test, yes), self.multiply(self.subtract(1.0, test), no))


def own_normal(nt, attr):
    """The shading normal in the space the part was modelled in, and the nodes made for it. `attr(name)`: the vector
    output of an Attribute node. The transform is the joined mesh's (none) or, on an object left alone, its own."""
    m = Maths(nt)
    n = m.node("VectorTransform", m.node("NewGeometry").outputs["Normal"], vector_type="NORMAL", convert_from="WORLD",
               convert_to="OBJECT").outputs[0]
    v = m.node("CombineXYZ", *(m.dot(n, attr(a)) for a in AXES)).outputs[0]
    return m.node("VectorMath", v, operation="NORMALIZE").outputs["Vector"], m.made


def group():
    """Normal, Vector, Blend -> where each of the three pictures is read, and their weights."""
    ng = bpy.data.node_groups.get(GROUP)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(GROUP, "ShaderNodeTree")
    for name, kind, way in (("Normal", "Vector", "INPUT"), ("Vector", "Vector", "INPUT"), ("Blend", "Float", "INPUT"),
                            *((f"At {a}", "Vector", "OUTPUT") for a in "XYZ"),
                            *((f"Weight {a}", "Float", "OUTPUT") for a in "XYZ")):
        ng.interface.new_socket(name, in_out=way, socket_type="NodeSocket" + kind)
    m = Maths(ng)
    given, out = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    signed = m.node("SeparateXYZ", given.outputs["Normal"]).outputs
    co = m.node("SeparateXYZ", given.outputs["Vector"]).outputs
    # No blend is a very narrow one here; Cycles' own test for a single side is what the clamps below come to.
    blend = m.maximum(given.outputs["Blend"], 1e-4)
    n = [m.absolute(s) for s in signed]
    total = m.maximum(m.add(m.add(n[0], n[1]), n[2]), 1e-9)
    n = [m.divide(s, total) for s in n]
    limit = m.multiply_add(blend, 0.5, 0.5)
    rest = m.subtract(1.0, limit)

    def two(a, b):
        """The weight of `a` where only `a` and `b` meet."""
        share = m.divide(a, m.maximum(m.add(a, b), 1e-9))
        w = m.divide(m.subtract(share, m.multiply(m.subtract(1.0, blend), 0.5)), blend)
        return m.minimum(m.maximum(w, 0.0), 1.0)

    x, y, z = n
    three = [m.divide(m.add(m.multiply(m.subtract(2.0, limit), s), m.subtract(limit, 1.0)),
                      m.subtract(m.multiply(limit, 2.0), 1.0)) for s in n]
    xy, yz, xz = two(x, y), two(y, z), two(x, z)
    no_z = m.less_than(z, m.multiply(rest, m.add(x, y)))
    no_x = m.less_than(x, m.multiply(rest, m.add(y, z)))
    no_y = m.less_than(y, m.multiply(rest, m.add(x, z)))
    cases = ((no_z, (xy, m.subtract(1.0, xy), 0.0)), (no_x, (0.0, yz, m.subtract(1.0, yz))),
             (no_y, (xz, 0.0, m.subtract(1.0, xz))))
    for i, a in enumerate("XYZ"):
        w = three[i]
        for test, weights in reversed(cases):
            w = m.pick(test, weights[i], w)
        ng.links.new(w, out.inputs[f"Weight {a}"])
    # No side is mirrored: which way the picture runs turns with the side.
    flip = lambda test, c: m.pick(test, m.subtract(1.0, c), c)  # noqa: E731
    for a, u, v in (("X", flip(m.less_than(signed[0], 0.0), co[1]), co[2]),
                    ("Y", flip(m.greater_than(signed[1], 0.0), co[0]), co[2]),
                    ("Z", flip(m.greater_than(signed[2], 0.0), co[1]), co[0])):
        ng.links.new(m.node("CombineXYZ", u, v).outputs[0], out.inputs[f"At {a}"])
    return ng


def flat(nt, tex, normal):
    """The same picture as the Box-projected Image Texture `tex`, from `normal`: ({output name: socket}, nodes)."""
    m = Maths(nt)
    box = nt.nodes.new("ShaderNodeGroup")
    m.made.append(box)
    box.node_tree = group()
    nt.links.new(normal, box.inputs["Normal"])
    box.inputs["Blend"].default_value = tex.projection_blend
    given = tex.inputs["Vector"]
    source = given.links[0].from_socket if given.links else m.node("TexCoord").outputs["UV"]
    nt.links.new(source, box.inputs["Vector"])
    color = alpha = None
    for a in "XYZ":
        t = m.node("TexImage", box.outputs[f"At {a}"], image=tex.image, interpolation=tex.interpolation,
                   extension=tex.extension, projection="FLAT")
        for k in ("frame_current", "frame_duration", "frame_offset", "frame_start", "use_auto_refresh", "use_cyclic"):
            setattr(t.image_user, k, getattr(tex.image_user, k))
        w = box.outputs[f"Weight {a}"]
        c = m.node("VectorMath", t.outputs["Color"], operation="SCALE")
        nt.links.new(w, c.inputs["Scale"])
        c, al = c.outputs["Vector"], m.multiply(t.outputs["Alpha"], w)
        color = c if color is None else m.node("VectorMath", color, c).outputs["Vector"]
        alpha = al if alpha is None else m.add(alpha, al)
    return {"Color": color, "Alpha": alpha}, m.made

"""Which shader trees legacy.py folds into one Principled BSDF. python3 test_legacy.py (no Blender needed)."""
from types import SimpleNamespace as NS

import legacy


def material(*kinds):
    """A material whose output takes a chain of Mix Shaders over one closure of each kind."""
    nodes = {}

    def node(kind, *below):
        ins = [NS(type="SHADER", links=[NS(from_node=b)]) for b in below]
        n = NS(name=f"{kind} {len(nodes)}", bl_idname=kind, inputs=ins)
        nodes[n.name] = n
        return n

    src = node(kinds[0])
    for k in kinds[1:]:
        src = node("ShaderNodeMixShader", src, node(k))
    out = NS(name="out", bl_idname="ShaderNodeOutputMaterial", is_active_output=True,
             inputs={"Surface": NS(links=[NS(from_node=src)])})

    class Nodes(dict):
        def __iter__(self):
            return iter(self.values())

    return NS(use_nodes=True, node_tree=NS(nodes=Nodes(nodes | {"out": out})))


P, T, E, D = "ShaderNodeBsdfPrincipled", "ShaderNodeBsdfTransparent", "ShaderNodeEmission", "ShaderNodeBsdfDiffuse"
for kinds, folds in [((P,), False), ((P, T), False), ((P, E), False), ((D,), True), ((P, D), True), ((P, P), True),
                     ((P, P, T), True)]:
    assert legacy.needs_modernizing(material(*kinds)) is folds, kinds
print("ok")

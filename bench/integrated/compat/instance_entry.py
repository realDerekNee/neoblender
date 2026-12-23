"""Load before the unmodified instance capture, inside a disposable Blender process."""
import sys
from pathlib import Path
from types import SimpleNamespace

import bpy

here = Path(__file__).resolve().parent
huge = here.parents[1] / "huge"
sys.path[:0] = [str(here), str(huge), str(huge / "bridge")]
import atlas_surface
from compat_surface import Compatible, bind_particles, warn


def mixed_output(mat):
    if not mat or not mat.node_tree:
        return None
    return next((n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL"
                 and n.is_active_output and n.target in ("CYCLES", "ALL")
                 and n.inputs[0].is_linked and n.inputs[1].is_linked), None)


def split_medium(mat):
    # A null boundary in the instance backend can only carry a medium.
    # Duplicate the graph in the disposable scene, never the source file.
    surface, medium = mat.copy(), mat.copy()
    for copy, index in ((surface, 1), (medium, 0)):
        output = mixed_output(copy)
        copy.node_tree.links.remove(output.inputs[index].links[0])
        if index == 0 and output.inputs["Displacement"].is_linked:
            copy.node_tree.links.remove(output.inputs["Displacement"].links[0])
    warn(f"{mat.name_full}: mixed boundary uses a slightly inset medium shell, thin/open surfaces approximate")
    return surface, medium


def split_objects(mixed):
    # The instance table shares geometry. Separate material slots on each
    # object preserve material identity when several objects share a mesh.
    pairs = {}
    for obj in list(bpy.data.objects):
        if obj.type != "MESH" or obj.hide_render or obj.library or not obj.users_collection:
            continue
        slots = [s.material for s in obj.material_slots]
        if not any(m in mixed for m in slots):
            continue
        shell = obj.copy()
        shell.data = obj.data
        for collection in obj.users_collection:
            collection.objects.link(shell)
        for i, mat in enumerate(slots):
            if mat in mixed:
                if mat not in pairs:
                    pairs[mat] = split_medium(mat)
                surface, medium = pairs[mat]
                obj.material_slots[i].link = "OBJECT"
                obj.material_slots[i].material = surface
            else:
                if None not in pairs:
                    empty = bpy.data.materials.new("Unoccupied medium boundary")
                    empty.use_nodes = True
                    nodes = empty.node_tree.nodes
                    node = nodes.new("ShaderNodeBsdfTransparent")
                    output = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
                    empty.node_tree.links.new(node.outputs[0], output.inputs[0])
                    pairs[None] = empty
                medium = pairs[None]
            shell.material_slots[i].link = "OBJECT"
            shell.material_slots[i].material = medium
        offset = shell.modifiers.new("Separate surface and medium", "DISPLACE")
        offset.direction = "NORMAL"
        offset.mid_level = 0.0
        offset.strength = -0.0002 / max(1e-6, max(map(abs, obj.scale)))


register = bpy.utils.register_class


def install(engine):
    if getattr(engine, "bl_idname", None) == "NB_INSTANCE_CAPTURE":
        bpy.utils.register_class = register
        from world_input import prepare
        prepare(engine.render.__globals__, warn)
        mats = [m for m in bpy.data.materials if m.node_tree]
        mixed = {m for m in mats if mixed_output(m) and not mixed_output(m).inputs[1].links[0].from_node.type.startswith("BSDF_")}
        # Evaluated instances may have no source object or material slot.
        # Provide Blender's default surface only at the failed lookup.
        default = bpy.data.materials.new("Default surface")
        default.use_nodes = True
        scope = engine.render.__globals__
        mesh_object = scope["mesh_object"]

        class Slots:
            def __init__(self, slots):
                self.slots = slots

            def __getitem__(self, k):
                if k < len(self.slots) and self.slots[k].material:
                    return self.slots[k]
                warn("empty material slot uses Blender default surface")
                return SimpleNamespace(material=default)

        def mesh_with_defaults(obj, mesh):
            if len(obj.material_slots) and all(slot.material for slot in obj.material_slots):
                return mesh_object(obj, mesh)
            proxy = SimpleNamespace(name=obj.name, pass_index=obj.pass_index, color=obj.color,
                                    material_slots=Slots(obj.material_slots))
            return mesh_object(proxy, mesh)

        scope["mesh_object"] = mesh_with_defaults
        if mixed:
            split_objects(mixed)
        if any(n.type == "PARTICLE_INFO" for m in [*mats, *bpy.data.node_groups]
               for n in (m.node_tree.nodes if isinstance(m, bpy.types.Material) else m.nodes)):
            bind_particles(engine)
    return register(engine)


atlas_surface.Surface = Compatible
bpy.utils.register_class = install

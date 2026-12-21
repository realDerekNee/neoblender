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


register = bpy.utils.register_class


def install(engine):
    if getattr(engine, "bl_idname", None) == "NB_INSTANCE_CAPTURE":
        bpy.utils.register_class = register
        from world_input import prepare
        prepare(engine.render.__globals__, warn)
        mats = [m for m in bpy.data.materials if m.node_tree]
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
            proxy = SimpleNamespace(name=obj.name, original=obj.original, pass_index=obj.pass_index, color=obj.color,
                                    material_slots=Slots(obj.material_slots))
            return mesh_object(proxy, mesh)

        scope["mesh_object"] = mesh_with_defaults
        if any(n.type == "PARTICLE_INFO" for m in [*mats, *bpy.data.node_groups]
               for n in (m.node_tree.nodes if isinstance(m, bpy.types.Material) else m.nodes)):
            bind_particles(engine)
    return register(engine)


atlas_surface.Surface = Compatible
bpy.utils.register_class = install

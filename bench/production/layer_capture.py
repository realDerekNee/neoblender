"""Layer-specific data attached to evaluated geometry blocks, never material slots."""

import bpy
import numpy as np


def motion(scene, layer):
    # Sample only for vector output. Store transforms per object, never per vertex.
    frame, sub = scene.frame_current, scene.frame_subframe
    samples = []
    try:
        for delta in (0, -1, 1):
            scene.frame_set(frame + delta, subframe=sub)
            layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            camera = scene.camera.evaluated_get(dg)
            r = scene.render
            proj = camera.calc_matrix_camera(
                dg, x=r.resolution_x, y=r.resolution_y, scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y
            )
            clip = proj @ camera.matrix_world.normalized().inverted()
            samples.append({o.name: np.array(clip @ o.matrix_world) for o in layer.objects})
    finally:
        scene.frame_set(frame, subframe=sub)
    return samples


def receivers(collection):
    # A list of excludes alone affects only those receivers. A positive
    # membership makes all unlisted objects ineligible for this emitter.
    if not collection:
        return None
    entries = [(e.object, e.light_linking.link_state) for e in collection.collection_objects]
    child = [(e.collection, e.light_linking.link_state) for e in collection.collection_children]
    default = not any(state == "INCLUDE" for _, state in entries + child)
    table = {o.name: state == "INCLUDE" for c, state in child for o in c.all_objects}
    table.update({o.name: state == "INCLUDE" for o, state in entries})
    return default, table


class LayerCapture:
    def __init__(self, scene, layer, result, transforms):
        self.layer = layer
        self.transforms = transforms
        self.links = []
        self.result = result

        self.ids = [{}, {}, {}]
        self.metadata = []
        result.update(
            crypto_depth=layer.pass_cryptomatte_depth
            if any(getattr(layer, "use_pass_cryptomatte_" + k) for k in ("object", "material", "asset"))
            else 0,
            view_layer=layer.name,
            film_transparent=scene.render.film_transparent,
            identities=self.ids,
            layer_blocks=self.metadata,
        )

    def light(self, o):
        self.links.append(receivers(o.original.light_linking.receiver_collection))

    def identity(self, kind, name):
        table = self.ids[kind]
        return table.setdefault(name, len(table) + 1)

    def block(self, o, mat, matrix):
        original = o.original
        name = original.name
        asset = original
        while asset.parent:
            asset = asset.parent
        holdout = original.is_holdout or original.holdout_get(view_layer=self.layer)
        if mat and mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type == "OUTPUT_MATERIAL" and node.is_active_output:
                    holdout |= any(l.from_node.type == "HOLDOUT" for l in node.inputs["Surface"].links)
        hidden = not o.visible_camera or original.indirect_only_get(view_layer=self.layer)
        flags = int(holdout) | (int(hidden) << 1) | (int(original.is_shadow_catcher) << 2)
        record = {
            "ids": [
                self.identity(0, name),
                self.identity(1, mat.name if mat else "Material"),
                self.identity(2, asset.name),
            ],
            "flags": flags,
            "receiver": name,
            "indices": [original.pass_index, mat.pass_index if mat else 0],
        }
        if self.transforms and all(name in s for s in self.transforms):
            inv = np.linalg.inv(matrix.astype(np.float64))
            record["projection"] = [(s[name] @ inv).tolist() for s in self.transforms]
        self.metadata.append(record)

    def finish(self):
        lights = [link for link, l in zip(self.links, self.result["lights"], strict=True) if l["energy"] > 0]
        slots = [i for i, link in enumerate(lights) if link]
        if len(slots) > 32:
            raise ValueError("at most 32 independently linked analytic lights")
        self.result["link_bits"] = [slots.index(i) + 1 if link else 0 for i, link in enumerate(lights)]
        for record in self.metadata:
            name = record.pop("receiver")
            record["deny"] = sum(
                1 << k for k, i in enumerate(slots) if not lights[i][1].get(name, lights[i][0])
            )

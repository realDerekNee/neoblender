"""Layer-specific data attached to evaluated geometry blocks, never material slots."""

import struct

import numpy as np


def motion(scene, layer):
    import bpy

    # Only store vertex snapshots for shape keys and modified meshes. The
    # camera clip matrix must be sampled at each time, including lens changes.
    frame, sub = scene.frame_current, scene.frame_subframe
    samples = []
    try:
        for delta in (-1, 1, 0):
            scene.frame_set(frame + delta, subframe=sub)
            layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            camera = scene.camera.evaluated_get(dg)
            r = scene.render
            proj = camera.calc_matrix_camera(
                dg,
                x=r.resolution_x,
                y=r.resolution_y,
                scale_x=r.pixel_aspect_x,
                scale_y=r.pixel_aspect_y,
            )
            clip = proj @ camera.matrix_world.normalized().inverted()
            sample = {}
            for obj in layer.objects:
                o = obj.evaluated_get(dg)
                matrix = np.array(clip @ o.matrix_world)
                deform = None
                if o.type == "MESH" and (obj.data.shape_keys or any(m.show_render for m in obj.modifiers)):
                    mesh = o.data
                    xyz = np.empty((len(mesh.vertices), 3), np.float32)
                    mesh.vertices.foreach_get("co", xyz.ravel())
                    loops = np.empty(len(mesh.loops), np.int32)
                    mesh.loops.foreach_get("vertex_index", loops)
                    deform = xyz, loops
                sample[obj.name_full] = matrix, deform
            samples.append(sample)
    finally:
        scene.frame_set(frame, subframe=sub)
    return [samples[2], samples[0], samples[1]]


def receivers(collection):
    # A list of excludes alone affects only those receivers. A positive
    # membership makes all unlisted objects ineligible for this emitter.
    if not collection:
        return None
    # CollectionObject and CollectionChild expose link settings only.
    # The corresponding IDs live in parallel, identically ordered collections.
    entries = [
        (o, e.light_linking.link_state)
        for o, e in zip(collection.objects, collection.collection_objects, strict=True)
    ]
    child = [
        (c, e.light_linking.link_state)
        for c, e in zip(collection.children, collection.collection_children, strict=True)
    ]
    default = not any(state == "INCLUDE" for _, state in entries + child)
    table = {o.name: state == "INCLUDE" for c, state in child for o in c.all_objects}
    table.update({o.name: state == "INCLUDE" for o, state in entries})
    return default, table


class LayerCapture:
    def __init__(self, scene, layer, result, transforms):
        self.layer = layer
        self.transforms = transforms
        self.links = []
        self.instancer_flags = 0
        self.instancers = {}
        self.siblings = ()
        self.members = None
        self.placed = False
        self.instance_key = 0
        self.result = result

        self.ids = [{}, {}, {}]
        self.metadata = []
        result.update(
            crypto_depth=layer.pass_cryptomatte_depth
            if any(getattr(layer, "use_pass_cryptomatte_" + k) for k in ("object", "material", "asset"))
            else 0,
            view_layer=layer.name,
            film_transparent=scene.render.film_transparent,
            pass_alpha_threshold=layer.pass_alpha_threshold,
            transparent_bounces=scene.cycles.transparent_max_bounces,
            min_transparent_bounces=getattr(scene.cycles, "min_transparent_bounces", 0),
            volume_bounces=scene.cycles.volume_bounces,
            separate_catcher=layer.cycles.use_pass_shadow_catcher,
            ao_distance=(
                getattr(getattr(scene.world, "light_settings", None), "distance", 10.0)
                if layer.use_pass_ambient_occlusion
                else 0
            ),
            identities=self.ids,
            layer_blocks=self.metadata,
        )

    def light(self, o):
        links = o.original.light_linking
        self.links.append((receivers(links.receiver_collection), receivers(links.blocker_collection)))

    def instancer(self, parent):
        """A linked source object need not have a base in the current view layer."""
        self.placed = parent is not None
        if parent is None:
            self.instancer_flags = self.instance_key = 0
            for sibling in self.siblings:
                sibling.instancer_flags = 0
            return
        key = parent.as_pointer()
        if key not in self.instancers:
            o = parent.original
            holdout = o.is_holdout or o.holdout_get(view_layer=self.layer)
            hidden = not parent.visible_camera or o.indirect_only_get(view_layer=self.layer)
            bits = int(holdout) | (int(hidden) << 1)
            for i, sibling in enumerate(self.siblings, 1):
                sibling.instancer(parent)
                bits |= sibling.instancer_flags << (2 * i)
            self.instancers[key] = bits
        # Do not pool bases that happen to agree only in the first layer.
        self.instance_key = self.instancers[key]
        self.instancer_flags = self.instance_key & 3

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
        flags |= self.instancer_flags
        if o.visible_camera and not (
            o.visible_diffuse or o.visible_glossy or o.visible_transmission or o.visible_shadow
        ):
            flags |= 8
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
        if self.transforms and all(original.name_full in s for s in self.transforms):
            inv = np.linalg.inv(matrix.astype(np.float64))
            record["projection"] = [(s[original.name_full][0] @ inv).tolist() for s in self.transforms]
        if self.members is not None and not self.placed and original not in self.members:
            record["outside"] = True
        self.metadata.append(record)
        for i, sibling in enumerate(self.siblings, 1):
            sibling.placed = self.placed
            sibling.instancer_flags = (self.instance_key >> (2 * i)) & 3
            sibling.block(o, mat, matrix)

    def deformation(self, o, local, corners, selected, folder):
        record = self.metadata[-1]
        if "projection" not in record or self.instancer_flags:
            return
        tracks = [s[o.original.name_full] for s in self.transforms]
        if not any(d is not None for _, d in tracks):
            return
        if not all(d is not None and d[0].shape == local.shape and np.array_equal(corners, d[1])
                   for _, d in tracks) or not np.allclose(tracks[0][1][0], local, atol=1e-6):
            record["motion_limit"] = "evaluated topology changed, rigid projection only"
            return
        if all(np.array_equal(d[0], local) for _, d in tracks):
            return
        index = len(self.metadata) - 1
        target = folder / f"deform{index}.npy"
        shape = (len(selected), 3, 3, 3)
        stream = np.lib.format.open_memmap(target, mode="w+", dtype="<f4", shape=shape)
        for axis, (_, (xyz, _)) in enumerate(tracks):
            stream[:, axis] = xyz[corners[selected]]
        stream.flush()
        record.update(deform=index, first_triangle=self.result["triangles"],
                      projection=[m.tolist() for m, _ in tracks])

    def finish(self):
        lights = [link for link, l in zip(self.links, self.result["lights"], strict=True) if l["energy"] > 0]
        slots = [i for i, link in enumerate(lights) if any(link)]
        if len(slots) > 32:
            raise ValueError("at most 32 independently linked analytic lights")
        self.result["link_bits"] = [slots.index(i) + 1 if any(link) else 0 for i, link in enumerate(lights)]
        for record in self.metadata:
            name = record.pop("receiver")
            for channel, key in enumerate(("deny", "skip_shadow")):
                mask = 0
                for bit, i in enumerate(slots):
                    rule = lights[i][channel]
                    if rule and not rule[1].get(name, rule[0]):
                        mask |= 1 << bit
                record[key] = mask


class Instances:
    """Keep the first occurrence in the regular BLAS. Remap later placements
    to that exact evaluated surface, including all of its material splits.
    """

    def __init__(self, result, stream, exact_inputs=False):
        self.exact_inputs = exact_inputs
        if exact_inputs:
            result["instance_info"] = True
        self.seen = {}
        self.assets = []
        self.result, self.stream = result, stream
        self.count = 0
        self.triangles = 0

    def repeated(self, o, m, flags, instance=None):
        key = (o.original.as_pointer(), o.data.as_pointer(), flags)
        if key not in self.seen:
            # Do not use a singular placement as the basis for the rest.
            if abs(m.to_3x3().determinant()) > 1.0e-20:
                self.seen[key] = (len(self.result["blocks"]), m.inverted_safe())
            return False
        entry = self.seen[key]
        if len(entry) == 2:
            # Filled by finish_base on successful export.
            raise ValueError("incomplete instance base")
        first, inv, end = entry[:3]
        if first == end:
            return True
        if len(entry) == 3:
            count = sum(b[1] for b in self.result["blocks"][first:end])
            self.seen[key] = (*entry, len(self.assets), count)
            self.assets.append([first, end])
        _, inv, _, index, count = self.seen[key]
        transform = m @ inv
        if self.exact_inputs:
            # Reconstructing Location from a relative matrix is not stable
            # enough for procedural nodes consuming the float bit pattern.
            random = (instance.random_id & 0xFFFFFFFF) / 4294967295.0
            self.stream.write(struct.pack("<I16f", index, *transform[0], *transform[1],
                                          *transform[2], *m.translation, random))
        else:
            self.stream.write(struct.pack("<I12f", index, *transform[0], *transform[1], *transform[2]))
        self.count += 1
        self.triangles += count
        return True

    def finish_base(self, o, flags):
        key = (o.original.as_pointer(), o.data.as_pointer(), flags)
        if key in self.seen:
            self.seen[key] = (*self.seen[key], len(self.result["blocks"]))

    def finish(self):
        self.result.update(
            instance_assets=self.assets,
            extra_instances=self.count,
            expanded_triangles=self.triangles + self.result["triangles"],
        )

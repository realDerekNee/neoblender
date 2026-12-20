"""Attach resolved texture slots to the instanced export and its edit map."""

from node_graph import Compiler


class Surface(Compiler):
    instanced = True

    def __init__(self, out, images, atlas, bindings, previous=None):
        super().__init__(out, images)
        self.atlas = atlas
        self.bindings = bindings
        self.previous = previous

    def image_layout(self, im):
        return self.atlas.layout(im)

    def image_slot(self, im, space, w, h, packed, count, padded):
        # The compiler resolves missing files to a constant before this hook.
        # Those images have no atlas entry to look up, even on an edit.
        if self.previous is not None:
            entry = self.previous.get(im.name_full)
            if not entry or tuple(entry[1:]) != (padded, packed):
                raise ValueError("image binding changed, capture again")
            self.images[im.as_pointer(), packed] = entry[0], padded
        index, size = super().image_slot(im, space, w, h, packed, count, padded)
        self.bindings[im.name_full] = index, size, packed
        return index, size

    def store_image(self, *args):
        self.atlas.store(*args)

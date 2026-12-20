"""Original color texels for directly connected file images on first open."""
from pathlib import Path
import json


def source_image(socket):
    if not socket or not socket.is_linked or len(socket.links) != 1:
        return None
    link = socket.links[0]
    node = link.from_node
    if (node.type != "TEX_IMAGE" or node.mute or link.from_socket.name != "Color"
            or node.inputs["Vector"].is_linked or node.extension != "REPEAT"
            or node.projection != "FLAT" or node.interpolation != "Linear"):
        return None
    image = node.image
    if (not image or image.source != "FILE" or image.packed_file or image.is_dirty
            or image.colorspace_settings.name != "sRGB" or image.library):
        return None
    return image


def rgb_shape(header):
    if (len(header) != 29 or header[:16] != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
            or header[24:] != bytes([8, 2, 0, 0, 0])):
        return None
    width, height = [int.from_bytes(header[i:i+4], "big") for i in (16, 20)]
    if not (1 <= width <= 2048 and 1 <= height <= 2048):
        return None
    return width, height


def publish_colors(materials, out):
    """Send the independent reader a bounded list before dependency evaluation."""
    import bpy
    found, names = {}, {}
    used = 0
    for material in materials:
        if not material.node_tree:
            continue
        for node in material.node_tree.nodes:
            if node.type != "BSDF_PRINCIPLED":
                continue
            image = source_image(node.inputs.get("Base Color"))
            if not image or image.name_full in names:
                continue
            path = Path(bpy.path.abspath(image.filepath))
            if not path.is_absolute() or path.suffix.lower() != ".png":
                continue
            if path not in found:
                try:
                    if not path.is_file() or path.stat().st_size > 20 << 20:
                        continue
                    with path.open("rb") as f:
                        shape = rgb_shape(f.read(29))
                except OSError:
                    continue
                if not shape:
                    continue
                width, height = shape
                if used + width*height > 40 << 20 or len(found) >= 64:
                    continue
                found[path] = dict(path=str(path), width=width, height=height)
                used += width * height
            names[image.name_full] = str(path)
    (out / "colors.json").write_text(json.dumps(list(found.values())))
    return names

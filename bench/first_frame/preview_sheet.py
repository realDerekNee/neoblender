"""Stack two full-width pages of equal pitch in one CPU render."""
from struct import unpack_from, pack_into


def split_image(source, size, tiles):
    # Physical first page at the bottom. Decode both common TGA origins.
    header = bytearray(source[:18])
    if (len(header) != 18 or header[1:3] != b"\0\x02" or header[16] != 24
            or header[17] & 0xD0 or not 1 <= tiles <= 32 or not 0 < size <= 256):
        raise ValueError("invalid uncompressed RGB sheet")
    w, h = unpack_from("<HH", header, 12)
    if (w, h) != (4*size, ((tiles+3)//4)*size):
        raise ValueError("sheet dimensions changed")
    src = memoryview(source)[18+header[0]:]
    pitch = 3*w
    if len(src) < pitch*h:
        raise ValueError("short CPU sheet")
    flip = bool(header[17] & 32)
    header[0] = header[17] = 0
    pack_into("<4H", header, 8, 0, 0, w, w)
    for base in range(0, h, w):
        data = bytearray(18+pitch*w)
        data[:18] = header
        n = min(w, h-base)
        if flip:
            for j in range(n):
                offset = (h-base-1-j)*pitch
                data[18+j*pitch:18+(j+1)*pitch] = src[offset:offset+pitch]
        else:
            data[18:18+pitch*n] = src[base*pitch:(base+n)*pitch]
        yield data


def stack(pages, widths):
    work = list(pages)
    while work:
        page = work.pop(0)
        group = [page]
        if len(page["rows"]) == 16:
            for i, other in enumerate(work):
                if widths[page["page"]] == widths[other["page"]]:
                    group.append(work.pop(i))
                    break
        yield group


def bake_stack(scene, out, batch, by_name, pitch, threads):
    from materials import Materials
    import numpy as np
    m = Materials()
    for data in batch:
        for name, node, index, field in data["rows"]:
            m.tiles.append((by_name[name], node, index, field))
            m.table[name] = dict(displacement_bump=name in data["bump"])
        m.hair_grid.update(data["hair"])
        for name, plane in data["planes"].items():
            m.planes[name] = np.array(plane, dtype=np.float32)
    index = batch[0]["page"]
    if m.bake(scene, size=pitch, threads=threads, first_page=index, prefix="sheet", stack=True) != 4:
        raise ValueError("unexpected UV projection")
    path = out / f"sheet{index}.tga"
    for data, raw in zip(batch, split_image(path.read_bytes(), pitch, len(m.tiles)), strict=True):
        (out / f"predicted{data['page']}.tga").write_bytes(raw)
    path.unlink()
    return m.render_ms

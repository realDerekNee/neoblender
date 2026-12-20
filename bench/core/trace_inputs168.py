"""Read the two archived perfume file schemas. Never modify the inputs or grant credit on this check."""

import hashlib
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from trace_score161 import dump, load, pm


def audit(root):
    ps = [
        root.parent / "round1" / k / "blend/perfume_glass.blend" for k in ("eq5", "eq6")
    ]
    a, b = [subprocess.check_output(["zstd", "-dcq", str(p)]) for p in ps]
    w = np.flatnonzero(np.frombuffer(a, "u1") != np.frombuffer(b, "u1"))
    assert a[:17] == b[:17] == b"BLENDER17-01v0503"
    off = 17
    bind = []
    while off < len(a):
        tag, sdna, _addr, n, num = struct.unpack_from("<4sIQQQ", a, off)
        off += 32
        if tag == b"DNA1":
            dna = a[off : off + n]
        for j in w[::4]:
            if off <= j < off + n:
                bind.append((tag, sdna, n, num, int(j - off), off))
        off += n
    assert off == len(a)

    def names(pos, kind):
        assert dna[pos : pos + 4] == kind
        n = struct.unpack_from("<I", dna, pos + 4)[0]
        s = dna[pos + 8 :].split(b"\x00", n)[:n]
        assert len(s) == n
        return (pos + 8 + sum(len(x) + 1 for x in s) + 3) & ~3, [x.decode() for x in s]

    pos, fields = names(4, b"NAME")
    pos, types = names(pos, b"TYPE")
    assert dna[pos : pos + 4] == b"TLEN"
    lengths = struct.unpack_from(f"<{len(types)}H", dna, pos + 4)
    pos = (pos + 4 + len(types) * 2 + 3) & ~3
    assert dna[pos : pos + 4] == b"STRC"
    nr = struct.unpack_from("<I", dna, pos + 4)[0]
    pos += 8
    stru = []
    for i in range(nr):
        ty, c = struct.unpack_from("<HH", dna, pos)
        pos += 4
        attrs = [struct.unpack_from("<HH", dna, pos + k * 4) for k in range(c)]
        pos += c * 4
        stru.append((ty, attrs))
    assert len(bind) == 5 and len(w) == 20
    hits = []
    for tag, s, n, c, delta, offset in bind:
        ty, attrs = stru[s]
        assert types[ty] == "Mesh" and lengths[ty] == n == 1960 and c == 1
        pos = 0
        for kind, index in attrs:
            name = fields[index]
            size = 8 if "*" in name else lengths[kind]
            for count in re.findall(r"\[(\d+)\]", name):
                size *= int(count)
            if pos <= delta < pos + size:
                hits.append(
                    {
                        "block": offset,
                        "byte": offset + pos,
                        "record": types[ty],
                        "type": types[kind],
                        "member": name,
                        "field_offset": pos,
                        "bytes": size,
                        "eq5": int.from_bytes(
                            a[offset + pos : offset + pos + size], "little", signed=True
                        ),
                        "eq6": int.from_bytes(
                            b[offset + pos : offset + pos + size], "little", signed=True
                        ),
                    }
                )
                assert (
                    pos == 1560
                    and types[kind] == "int"
                    and size == 4
                    and name == "face_sets_color_seed"
                )
            pos += size
        assert pos == n
    assert len(hits) == 5 and [p["byte"] + i for p in hits for i in range(4)] == list(w)
    assert len(a) == len(b)
    out = root / "round162"
    old = load(out / "prior.json")
    assert pm.digest(ps[0]) == old["eq5"] and pm.digest(ps[1]) == old["eq6"]
    dump(
        out / "blend-diff.json",
        {
            "eq5": old["eq5"],
            "eq6": old["eq6"],
            "plain_bytes": len(a),
            "eq5_plain": hashlib.sha256(a).hexdigest(),
            "eq6_plain": hashlib.sha256(b).hexdigest(),
            "differences": len(w),
            "records": hits,
            "eligible": False,
        },
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())

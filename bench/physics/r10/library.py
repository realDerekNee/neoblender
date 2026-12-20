"""Confirm the embedded path tracing library is identical for all R10 executables."""
from pathlib import Path
from hashlib import sha256
import struct
import json
from project import WORK, OUT, SRC, PROBE, AUDIT


def measure(path,source):
    data=path.read_bytes()
    assert source in data
    start=data.index(b'MTLB\x01\x80')
    size=struct.unpack_from("<Q",data,start+16)[0]
    assert 1000000<size<len(data)-start
    return sha256(data).hexdigest(),size,sha256(data[start:start+size]).hexdigest()


if __name__=="__main__":
    original=json.loads((OUT/"source.json").read_text())
    fixed=json.loads((OUT/"fixed/source.json").read_text())
    source=(SRC/"crates/neoblender-render/src/metal_pt.metal").read_bytes()
    for path,checksum in [(WORK/"integrated",original["hash"]["integrated"]),(WORK/"patched",fixed["production_sha"]),
                          (AUDIT/PROBE,original["hash"][PROBE])]:
        code,size,shader=measure(path,source)
        print(path.name,code,size,shader)
        assert code==checksum
        for meta in (original,fixed):
            assert (size,shader)==(meta["metallib_bytes"],meta["metallib_sha256"])

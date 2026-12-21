"""Strip only the five optional blocks. No whitespace or arithmetic normalization."""
from pathlib import Path
import hashlib,sys,re
def stripped(code,enabled):
    include=True
    nested=False
    data=[]
    count=0
    for line in code.splitlines(keepends=True):
        if line.strip()=='#ifdef NB_PACKED_LOBES':
            assert not nested
            include=enabled
            nested=True
            count+=1
        elif nested and line.strip()=='#else':
            include=not enabled
        elif nested and line.strip()=='#endif':
            include=True
            nested=False
        else:
            if nested:assert not line.lstrip().startswith('#')
            if include:data.append(line)
    assert not nested and count==5
    return ''.join(data)
def check(before,experiment,after):
    code=Path(after).read_text()
    for flag,src in [(False,before),(True,experiment)]:
        actual=stripped(code,flag).encode()
        assert actual==Path(src).read_bytes()
        print('NB_PACKED_LOBES',flag,len(actual),hashlib.sha256(actual).hexdigest())
if __name__=='__main__':check(*sys.argv[1:])

"""Compare all bytes after resolving only the two optional still macros."""
import ast, hashlib, subprocess, sys, pathlib
path='crates/neoblender-render/src/metal_pt.metal'
def generic(code):
    emit=True
    option=None
    result=[]
    counts={'NB_PACKED_LOBES':0, 'NB_STILL_EXTRAS':0}
    for line in code.splitlines(keepends=True):
        mark=line.strip()
        if mark in ('#ifdef NB_PACKED_LOBES','#ifdef NB_STILL_EXTRAS'):
            assert option is None
            option=mark.split()[1]
            counts[option]+=1
            emit=False
        elif option and mark=='#else':
            assert not emit
            emit=True
        elif option and mark=='#endif':
            option=None
            emit=True
        else:
            assert option is None or not mark.startswith('#')
            if emit: result.append(line)
    assert option is None and all(counts.values())
    print(counts)
    return ''.join(result).encode()
if __name__=='__main__':
    command=lambda v:subprocess.check_output(['git','show',v+':'+path])
    baseline=command('949f4295')
    candidate=command(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path(path).read_bytes()
    actual=generic(candidate.decode())
    assert actual==baseline
    print('exact match',len(actual),hashlib.sha256(actual).hexdigest())

    if len(sys.argv)>2:
        out=pathlib.Path(sys.argv[2])
        ranges=ast.literal_eval((out/'still_ranges.rs').read_text().removeprefix('&'))
        assert all(0 <= a <= b <= len(candidate) for a,b in ranges)
        assert all(b <= c for (_,b),(c,_) in zip(ranges,ranges[1:]))
        assembled=b''.join(candidate[a:b] for a,b in ranges)
        assert baseline==assembled==(out/'metal_pt.metal').read_bytes()
        print('runtime and offline bodies match baseline',len(ranges),'ranges')

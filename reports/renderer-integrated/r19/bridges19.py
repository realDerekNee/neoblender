from edit19 import *
roots={x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
for k in (sys.argv[1:] or ['aux','candidate','older','loose','probe','checked','guideFast','density']):
    d=w/'bridges'/k
    d.mkdir(parents=True,exist_ok=True)
    names=['bench']
    sp.run(['tar','-x','-C',d],input=git('archive',roots[k],*names),check=True)
    base=d/'target/release'
    (base/'examples').mkdir(parents=True,exist_ok=True)
    for rel in ['examples/instanced','libnbmesh.dylib','libnbplanes.dylib']:
        dst=base/rel
        src=(w/'bin'/k/dst.name if 'planes' not in rel else w/'src/target/release/libnbplanes.dylib')
        if not dst.is_symlink():dst.symlink_to(src)
        assert dst.resolve()==src.resolve()
    assert not git('diff','--name-only',roots[k],roots['candidate'],'--','bench/huge/film_planes.py')
    for line in git('ls-tree','-r',roots[k],'--',*names).decode().splitlines():
        hdr,f=line.split('\t',1)
        blob=(d/f).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()==hdr.split()[-1]
    print(k,roots[k])

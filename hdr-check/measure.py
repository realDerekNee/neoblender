"""Reproduce the PR screenshots, then integrate at a fixed budget.
Reads neoblender's own untonemapped color plane. No exposed or denoised PNG
is used to estimate the incoming radiance.
"""
import sys, os, json, hashlib, subprocess, struct
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path('audit73').resolve()))
import hdr73

side=sys.argv[1]
assert side in ('before','after')
out=Path('metrics').resolve()
out.mkdir(exist_ok=True)
binary=Path('product/target/release/neoblender').resolve()
revision=subprocess.check_output(['git','-C','product','rev-parse','HEAD'],text=True).strip()
data=dict(revision=revision,side=side,renders={})
FILE=Path('synthetic.hdr')
hdr73.write_map(FILE)
source=FILE.read_bytes()
sha=lambda contents:hashlib.sha256(contents).hexdigest()

# Decode the exact RLE RGBE data generated for #73. Match the renderer's
# mantissa convention. Average radiance before re-encoding to RGBE.
def decode(buf):
    pos=buf.index(b'+X 4096\n')+len(b'+X 4096\n')
    arr=np.empty((2048,4096,4),dtype=np.uint8)
    for row in arr:
        assert buf[pos:pos+4]==b'\x02\x02\x10\x00'
        pos+=4
        for c in range(4):
            x=0
            while x<4096:
                r,v=buf[pos:pos+2]
                n=r-128
                assert 1<=n<=127
                row[x:x+n,c]=v
                pos+=2
                x+=n
            assert x==4096
    assert pos==len(buf)
    return arr

src=decode(source)
def write_world(w):
    if w==4096:
        FILE.write_bytes(source)
        return
    h=w//2
    with FILE.open('wb') as f:
        f.write(f'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n'.encode())
        # Uncompressed interleaved RGBE scanlines are also valid Radiance.
        if w==8192:
            for row in src:
                f.write(np.repeat(row,2,axis=0).tobytes()*2)
            return
        n=4096//w
        for y in range(h):
            line=src[y*n:(y+1)*n]
            rgb=np.ldexp(line[:,:,:3].astype(np.float64),line[:,:,3:].astype(np.int32)-136)
            rgb=rgb.reshape(n,w,n,3).mean(axis=(0,2))
            e=np.frexp(rgb.max(axis=1))[1]
            dst=np.empty((w,4),dtype=np.uint8)
            dst[:,:3]=np.ldexp(rgb,8-e[:,None])
            dst[:,3]=e+128
            assert not dst[0,0]==dst[0,1]==2
            f.write(dst.tobytes())

def metrics(rgb):
    a=rgb.mean(axis=(0,1),dtype=np.float64)
    return dict(Y=float(a@[.2126,.7152,.0722]),mean=float(a.mean()),rgb=a.tolist())

def render(world,spp,w=320,h=200,seed=1):
    name=f'{world}-{spp}-{seed}'
    target=out/(name+'.png')
    env=dict(os.environ,NB_DUMP_AOV=str(out/name),NB_CACHE_DIR=str(out.parent/'isolated-cache'))
    cmd=[str(binary),'eval','hdr.nb','--pathtrace',str(target),'-W',str(w),'-H',str(h),
         '--device','cpu','--seed',str(seed),'-s',str(spp),'--no-denoise','--json']
    p=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=900)
    if p.returncode or 'could not be read' in p.stderr:
        raise RuntimeError([cmd,p.stdout[-600:],p.stderr[-600:]])
    meta=json.loads(p.stdout)['artifacts'][0]['details']
    assert meta['device']=='cpu' and meta['denoiser']=='none' and meta['requested_spp']==spp,meta
    pix=np.asarray(Image.open(target).convert('RGB'),dtype=np.float64)/255.
    lin=np.where(pix<=.04045,pix/12.92,((pix+.055)/1.055)**2.4)
    buf=(out/(name+'.aov')).read_bytes()
    assert struct.unpack('<II',buf[:8])==(w,h)
    raw=np.frombuffer(buf,offset=8,count=w*h*3,dtype='<f4').reshape(h,w,3)
    assert np.isfinite(raw).all()
    # Keep the original uncompressed color only, omit guide planes.
    (out/(name+'.f32')).write_bytes(raw.tobytes())
    (out/(name+'.aov')).unlink()
    row=dict(scene=metrics(raw),png_srgb_linear=metrics(lin),png_power22=metrics(pix**2.2),
        info=meta,sha=sha(target.read_bytes()),hdr_sha=sha(FILE.read_bytes()) if isinstance(world,int) else None)
    if world==4096 and spp==16:
        ref=Path(f'audit73-results/hdr-{side}.png')
        diff=np.abs(pix*255.-np.asarray(Image.open(ref).convert('RGB')))
        row.update(pr_sha=sha(ref.read_bytes()),pr_max_delta=float(diff.max()))
    data['renders'][name]=row
    (out/'metrics.json').write_text(json.dumps(data,indent=2)+'\n')
    print(side,name,'scene Y %.7f  avg %.7f  display linear Y %.7f  avg %.7f  PR delta %s'%(
            row['scene']['Y'],row['scene']['mean'],row['png_srgb_linear']['Y'],
            row['png_srgb_linear']['mean'],row.get('pr_max_delta','-')),flush=True)

Path('hdr.nb').write_text(hdr73.SCENE)
for width in [4096,1024,2048,8192,512,256]:
    write_world(width)
    if width==4096:
        render(width,16)
    render(width,2048)

for preset in ['studio','overcast','sunset','night_neon','dark_studio','sky','solid']:
    lines=hdr73.SCENE.splitlines()
    lines[2]='env("'+preset+'", strength=1'+(', color=#8099bb' if preset=='solid' else '')+')'
    if preset=='sky':
        lines.insert(2,'light_sun("sun", dir=(0,1,-1))')
    Path('hdr.nb').write_text('\n'.join(lines)+'\n')
    render(preset,512,128,80)

"""Disposable GPU post filter and auxiliary OIDN quality sweep, never run on a checkout."""

import sys
from pathlib import Path

d = Path(sys.argv[1]) / "crates/neoblender-render/src"
assert d.resolve().is_relative_to(Path("target/single").resolve())


def patch(name, marker, value):
    p = d / name
    assert not p.is_symlink()
    text = p.read_text()
    if marker is None:
        text += value
    else:
        assert text.count(marker) == 1, (p, marker)
        text = text.replace(marker, value)
    p.write_text(text)


patch(
    "oidn.rs",
    "                    set_quality(f);",
    """                    let aux = match std::env::var("NB_BENCH_FILTER").as_deref() {
                        Ok("guides5") => 5, Ok("guides4") | Ok("albedo4") => 4, _=>quality
                    };
                    (api.oidnSetFilterInt)(f, c_quality.as_ptr(), aux);""",
)
patch("oidn.rs", '==Ok("albedo");', '.is_ok_and(|v|v=="albedo"||v=="albedo4");')

patch(
    "pathtracer.rs",
    "                out = Some(v);\n            }\n        }\n        out.unwrap_or_else",
    """                let v=if std::env::var("NB_BENCH_FILTER").as_deref()==Ok("flat") {
                    assert!(!transmissive);
                    crate::metal_pt::flat(w,h,&v,&albedo,&normal).unwrap()
                }else{v};
                out = Some(v);
            }
        }
        out.unwrap_or_else""",
)
patch(
    "metal_pt.rs",
    None,
    r"""
pub fn flat(w:u32,h:u32, src:&[[f32;3]], a:&[[f32;3]], n:&[[f32;3]]) -> Result<Vec<[f32;3]>, String> {
    let g = gpu()?;
    static FILTER: OnceLock<Result<Pso,String>> = OnceLock::new();
    let pso = FILTER.get_or_init(||g.make_plain_pso("flat_probe")).as_ref().map_err(|e|e.clone())?;
    let len = (w as usize)*(h as usize);
    assert!(len == src.len() && len==a.len() && len==n.len() && len<=u32::MAX as usize);
    let src = buf_with(&g.dev,src).ok_or("src")?;
    let a = buf_with(&g.dev,a).ok_or("a")?;
    let n = buf_with(&g.dev,n).ok_or("n")?;
    let dim = buf_with(&g.dev, &[w,h]).ok_or("dim")?;
    let dst = g.dev.newBufferWithLength_options(12*len,MTLResourceOptions::StorageModeShared).ok_or("dst")?;
    let cb=g.queue.commandBuffer().ok_or("buffer")?;
    let enc=cb.computeCommandEncoder().ok_or("encoder")?;
    enc.setComputePipelineState(pso);
    for (i,b) in [&src,&a,&n,&dim,&dst].into_iter().enumerate() {
        unsafe { enc.setBuffer_offset_atIndex(Some(b),0,i); }
    }
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize{width:w as usize,height:h as usize,depth:1},
        MTLSize{width:16,height:8,depth:1}
    );
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(cb.status(),MTLCommandBufferStatus::Completed);
    Ok(unsafe {std::slice::from_raw_parts(dst.contents().as_ptr() as *const [f32;3],len)}.to_vec())
}
""",
)

patch(
    "metal_pt.metal",
    None,
    """
kernel void flat_probe(device const packed_float3 *color [[buffer(0)]],
                       device const packed_float3 *albedo [[buffer(1)]],
                       device const packed_float3 *normal [[buffer(2)]],
                       constant uint2 &size [[buffer(3)]],
                       device packed_float3 *dst [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    uint i=p.y*size.x+p.x;
    float3 c=color[i], a=albedo[i], n=normal[i];
    dst[i]=packed_float3(c);
    if(any(p<4u)||any(p+4u>=size)) return;
    // Only a completely flat guide patch qualifies. Quadratic decay
    // in the signal variance protects lighting and reflection edges.
    float3 sum=0.f, sq=0.f;
    for(int y=-4;y<=4;y+=2) for(int x=-4;x<=4;x+=2){
        uint j=uint(int(i)+y*int(size.x)+x);
        float3 da=float3(albedo[j])-a, dn=float3(normal[j])-n;
        if(dot(da,da)>1e-5f || dot(dn,dn)>1e-5f)return;
        float3 diff=float3(color[j])-c;
        sum+=diff;
        sq+=diff*diff;
    }
    float3 mean=sum*0.04f;
    float sigma=maxc(abs(c))*0.065f+0.0003f;
    float r=maxc(max(sq*0.04f-mean*mean,0.f))/(sigma*sigma);
    dst[i]=packed_float3(c+mean/(1.f+r*r));
}
""",
)

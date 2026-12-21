// Audit-only caller. No full film, auxiliary ideal-guide pass, denoising, retry or CPU fallback.
use neoblender_render::{PathTraceOptions, PixelRect, RenderDevice, pathtracer};
use std::{env,fs,path::Path};
fn main() {
    let a:Vec<_>=env::args().collect();
    let cap:u32=a[2].parse().unwrap();
    let pad:u32=a[3].parse().unwrap();
    assert!(pad<=64 && (1..=1024).contains(&cap) && cap!=160 && cap!=512);
    assert_eq!(env::var("NB_GUIDE_MODE").unwrap(),"integrated");
    assert_eq!(env::var("NB_WAVEFRONT").unwrap(),"1");
    assert_eq!(env::var("NB_RENDER_CORE").unwrap(),"0");
    let mut session=neoblender_dsl::SceneSession::new();
    session.eval_script(&fs::read_to_string(&a[1]).unwrap(),true).unwrap();
    let scene=&session.scene;
    neoblender_render::prepare_persistent();
    let frame=neoblender_kernel::evaluate_frame(scene,scene.timeline.start_frame as f64);
    let r=PixelRect{x:619-pad,y:393-pad,w:59+pad*2,h:69+pad*2};
    for arg in &a[5..] {
        let seed:u64=arg.parse().unwrap();
        assert!(seed!=7919);
        let opts=PathTraceOptions{width:1280,height:720,window:Some(r),samples:cap,denoise:false,
            seed,device:RenderDevice::Gpu,..Default::default()};
        pathtracer::arm_linear_capture();
        let (_,st)=neoblender_render::render_pathtrace_gpu_only(scene,&frame,&opts).expect("no fallback");
        assert_eq!(st.device,"metal");
        assert_eq!(st.denoiser,"none");
        let pixels=pathtracer::take_linear_capture().unwrap();
        assert_eq!(pixels.len(),(r.w*r.h) as usize);
        let mut raw=Vec::new();
        for row in pixels.chunks_exact(r.w as usize).skip(pad as usize).take(69) {
            for rgb in row.iter().skip(pad as usize).take(59) {
                for x in rgb { assert!(x.is_finite()); raw.extend(x.to_le_bytes()); }
            }
        }
        fs::write(Path::new(&a[4]).join(format!("{seed}.bin")),raw).unwrap();
        println!("ROI {seed} {} {} {cap} {pad}",st.device,st.denoiser);
    }
}

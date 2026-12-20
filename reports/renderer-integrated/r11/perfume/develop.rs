// Reproduce the frozen renderer's display conversion of saved floating-point beauty.
use std::io::Write;
use neoblender_render::{tonemap,PathTraceOptions};
fn main() {
    let opts=PathTraceOptions::default();
    assert!(tonemap::agx_is_exact());
    let src=std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    assert_eq!(src.len(),1280*720*3*4);
    let mut rgb=Vec::with_capacity(src.len()/4);
    for b in src.chunks_exact(12) {
        let c=std::array::from_fn(|k| f32::from_le_bytes(b[4*k..4*k+4].try_into().unwrap()));
        rgb.extend_from_slice(&tonemap::display_rgba8(c,opts.view,opts.exposure)[..3]);
    }
    let seed=std::env::args().nth(2).unwrap().parse().unwrap();
    let src=std::fs::read_to_string(std::env::args().nth(3).unwrap()).unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session.eval_script(&src, true).unwrap();
    if let Some(look)=&session.scene.environment.look {
        let mut im=neoblender_render::ImageBuffer::new(1280,720,[0,0,0,255]);
        for (a,b) in im.rgba.chunks_exact_mut(4).zip(rgb.chunks_exact(3)) { a[..3].copy_from_slice(b); }
        neoblender_render::apply_look(&mut im,look,seed);
        for (a,b) in im.rgba.chunks_exact(4).zip(rgb.chunks_exact_mut(3)) { b.copy_from_slice(&a[..3]); }
    }
    std::io::stdout().lock().write_all(&rgb).unwrap();
}

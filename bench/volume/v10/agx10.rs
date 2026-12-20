extern crate self as neoblender_ir;
#[path = "../../../crates/neoblender-ir/src/envvar.rs"]
pub mod envvar;
// CPU-only diagnostic transfer for pre-denoise statistics. Same installed LUT as the renderer.
#[path = "../../../crates/neoblender-render/src/tonemap.rs"]
#[allow(dead_code)]
mod tonemap;
mod cache_dir {
    pub fn neoblender_cache_dir() -> std::path::PathBuf {
        std::path::PathBuf::from("target/vol10/transfer")
    }
}
fn main() {
    use std::io::{Read, Write};
    let mut data = Vec::new();
    std::io::stdin().read_to_end(&mut data).unwrap();
    assert!(tonemap::agx_is_exact() && data.len() % 12 == 0);
    let mut out = Vec::with_capacity(data.len() / 4);
    for col in data.chunks_exact(12) {
        let pix = std::array::from_fn(|j| f32::from_le_bytes(col[j * 4..j * 4 + 4].try_into().unwrap()));
        let encoded = tonemap::display_rgba8(pix, tonemap::ViewTransform::AgX, 0.);
        out.extend_from_slice(&encoded[..3]);
    }
    std::io::stdout().write_all(&out).unwrap();
}

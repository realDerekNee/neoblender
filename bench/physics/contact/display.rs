// Compile standalone from the audit root. Route the LUT cache to the
// scratch directory. Run in a clean environment with NB_AGX_LUT pinned.
use std::io::{self, Read, Write};
extern crate self as neoblender_ir;
pub mod envvar {
    pub fn var(key: &str) -> Result<String, std::env::VarError> {
        std::env::var(format!("NB_{key}"))
    }
}
mod cache_dir {
    pub fn neoblender_cache_dir() -> std::path::PathBuf {
        std::env::var_os("AGX_SCRATCH").expect("AGX_SCRATCH missing").into()
    }
}
#[path = "../../../crates/neoblender-render/src/tonemap.rs"]
#[allow(dead_code)]
mod tonemap;

fn main() -> io::Result<()> {
    let exposure: f32 = std::env::args().nth(1).unwrap_or_else(|| "0".into()).parse().unwrap();
    assert!(tonemap::agx_is_exact(), "missing AgX LUT");
    let mut film = Vec::new();
    io::stdin().read_to_end(&mut film)?;
    assert_eq!(film.len() % 12, 0);
    let mut out = Vec::with_capacity(film.len() / 4);
    for pixel in film.chunks_exact(12) {
        let rgb: [f32;3] = std::array::from_fn(|i|f32::from_le_bytes(pixel[4*i..4*i+4].try_into().unwrap()));
        assert!(rgb.iter().all(|c| c.is_finite()));
        out.extend_from_slice(&tonemap::display_rgba8(rgb, tonemap::ViewTransform::AgX, exposure)[..3]);
    }
    io::stdout().write_all(&out)
}

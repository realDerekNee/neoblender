//! Apply the film's declared Studio display transform to a bottom-up,
//! scene-linear Cycles RGBA32F render. No image statistics or fitting.
//! Build with the exact Studio crates used to produce the timed movie.
use neoblender_ir::LookSettings;
use neoblender_render::{apply_look, tonemap, ImageBuffer, ViewTransform};
use rayon::prelude::*;
use std::io::{self, Read};
use std::path::Path;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 7, "width height view exposure vignette output.png");
    let width: u32 = args[1].parse().unwrap();
    let height: u32 = args[2].parse().unwrap();
    let view = ViewTransform::from_str_loose(&args[3]).expect("unknown view");
    let ev: f32 = args[4].parse().unwrap();
    let vignette: f32 = args[5].parse().unwrap();
    assert!(tonemap::agx_is_exact(), "need the same Blender AgX base LUT");
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input).unwrap();
    let stride = width as usize * 16;
    assert_eq!(input.len(), stride * height as usize);
    let mut image = ImageBuffer::new(width, height, [0, 0, 0, 255]);
    image
        .rgba
        .par_chunks_mut(width as usize * 4)
        .zip_eq(input.par_chunks(stride).rev())
        .for_each(|(out, row)| {
            for (rgba, px) in out.chunks_exact_mut(4).zip(row.chunks_exact(16)) {
                let [r, g, b, a] = std::array::from_fn(|i| {
                    f32::from_le_bytes(px[4 * i..4 * i + 4].try_into().unwrap())
                });
                assert!(a == 1.0 && r.is_finite() && g.is_finite() && b.is_finite());
                rgba.copy_from_slice(&tonemap::display_rgba8([r, g, b], view, ev));
            }
        });
    let look = LookSettings {
        vignette,
        chromatic: 0.,
        halation: 0.,
        grain: 0.,
    };
    apply_look(&mut image, &look, 42);
    image.save_png(Path::new(&args[6])).unwrap();
}

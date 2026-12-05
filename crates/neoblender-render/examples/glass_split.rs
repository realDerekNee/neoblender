//! Offline denoiser experiment for NB_GLASS_SPLIT=<prefix> and NB_DUMP_AOV=<prefix>.
//! The main renderer's estimator is unchanged; each component here uses the same
//! number of camera samples (including zeros), so addition recovers beauty.
use neoblender_render::{oidn, tonemap::display_rgba8, ImageBuffer, ViewTransform};
use std::path::Path;

const BRANCHES: [&str; 3] = ["other", "reflection", "transmission"];
fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn rgb(f: &[f32]) -> Vec<[f32; 3]> {
    f.chunks_exact(3).map(|v| [v[0], v[1], v[2]]).collect()
}
fn u32_at(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize
}
fn save(w: usize, h: usize, color: &[[f32; 3]], path: &str) {
    let mut image = ImageBuffer::new(w as u32, h as u32, [0, 0, 0, 255]);
    for (rgba, &c) in image.rgba.chunks_exact_mut(4).zip(color) {
        rgba.copy_from_slice(&display_rgba8(c, ViewTransform::AgX, 0.0));
    }
    image.save_png(Path::new(path)).unwrap();
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    assert!(a.len() == 3, "usage: glass_split <input prefix> <output prefix>");
    let b = std::fs::read(format!("{}.glass.aov", a[1])).unwrap();
    let beauty = std::fs::read(format!("{}.aov", a[1])).unwrap();
    assert_eq!(&b[0..4], b"NBG1");
    let (w, h, spp, branches) = (u32_at(&b, 4), u32_at(&b, 8), u32_at(&b, 12), u32_at(&b, 16));
    let n = w * h;
    assert_eq!(branches, 3);
    assert_eq!((u32_at(&beauty, 0), u32_at(&beauty, 4)), (w, h));
    assert_eq!(b.len(), 20 + n * 3 * 11 * 4);
    assert_eq!(beauty.len(), 8 + n * 3 * 3 * 4);
    let f = f32s(&b[20..]);
    let beauty = f32s(&beauty[8..]);
    let combined = rgb(&beauty[..n * 3]);
    let base_albedo = rgb(&beauty[n * 3..n * 6]);
    let base_normal = rgb(&beauty[n * 6..n * 9]);
    let mut recombined = vec![[0.0f32; 3]; n];
    let mut reconstructed = vec![[0.0f32; 3]; n];
    // Explicit CPU experiment. Never accidentally initialize the Metal device.
    std::env::set_var("NB_OIDN_DEVICE", "cpu");
    let (baseline, backend) = oidn::denoise_on_profile(
        w,
        h,
        &combined,
        Some(&base_albedo),
        Some(&base_normal),
        spp as u32,
        false,
        true,
    )
    .expect("CPU OIDN unavailable");
    assert_eq!(backend, "cpu");
    save(w, h, &baseline, &format!("{}_combined_oidn.png", a[2]));
    let mut report = Vec::new();
    for (branch, name) in BRANCHES.iter().enumerate() {
        let mut c = Vec::with_capacity(n);
        let mut albedo = Vec::with_capacity(n);
        let mut normal = Vec::with_capacity(n);
        let mut variance_sum = 0.0f64;
        let mut mean_sum = 0.0f64;
        let mut active = 0;
        for i in 0..n {
            let v = &f[(i * 3 + branch) * 11..][..11];
            let ci = [v[0], v[1], v[2]];
            c.push(ci);
            let mean = 0.2126 * ci[0] + 0.7152 * ci[1] + 0.0722 * ci[2];
            variance_sum += (v[3] - mean * mean).max(0.0) as f64;
            mean_sum += mean as f64;
            if v[10] > 0.0 {
                active += 1;
                albedo.push([v[4], v[5], v[6]]);
                normal.push([v[7], v[8], v[9]]);
            } else {
                // Sparse components may have no guide samples near a boundary;
                // fall back to the ordinary guide rather than inventing an edge.
                albedo.push(base_albedo[i]);
                normal.push(base_normal[i]);
            }
            for k in 0..3 {
                recombined[i][k] += ci[k];
            }
        }
        save(w, h, &c, &format!("{}_{}_raw.png", a[2], name));
        let den = if c.iter().all(|v| *v == [0.0; 3]) {
            c
        } else {
            let (den, backend) =
                oidn::denoise_on_profile(w, h, &c, Some(&albedo), Some(&normal), spp as u32, false, true)
                    .expect("CPU OIDN unavailable");
            assert_eq!(backend, "cpu");
            den
        };
        save(w, h, &den, &format!("{}_{}_oidn.png", a[2], name));
        for i in 0..n {
            for k in 0..3 {
                reconstructed[i][k] += den[i][k];
            }
        }
        report.push(serde_json::json!({
            "component":name, "mean_luminance":mean_sum/n as f64,
            "mean_sample_variance_luminance":variance_sum/n as f64,
            "mean_estimator_variance_luminance":variance_sum/(n*spp) as f64,
            "pixels_with_conditional_guide":active,
        }));
    }
    let max_error = combined
        .iter()
        .zip(&recombined)
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
        .fold(0.0f32, f32::max);
    save(w, h, &recombined, &format!("{}_recombined_raw.png", a[2]));
    save(w, h, &reconstructed, &format!("{}_split_oidn.png", a[2]));
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "width":w,"height":h,"spp":spp,"max_exact_partition_error":max_error,
            "components":report,
        }))
        .unwrap()
    );
}

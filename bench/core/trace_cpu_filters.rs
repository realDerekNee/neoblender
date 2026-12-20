// Appended to the disposable CPU-only copy of oidn.rs by trace_cpu_film.py.
// Never call denoise_scaled, the Metal assist policy or prepare_persistent here.
#[path = "joint_guides.rs"]
mod joint_guides;

pub fn cpu_filters78(folder: &std::path::Path, dest: &std::path::Path, transmissive: bool, local: bool) {
    use std::io::Write;
    assert_eq!(std::env::var("NB_OIDN_DEVICE").unwrap(), "cpu");
    let mut d = device().expect("CPU OIDN").lock().unwrap();
    assert_eq!(d.kind, "cpu");
    let data = std::fs::read(folder.join("raw.aov")).unwrap();
    let u = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap()) as usize;
    let (w, h) = (u(&data[..4]), u(&data[4..8]));
    assert_eq!((w, h, data.len()), (1280, 720, 8 + 36 * w * h));
    let all: Vec<[f32; 3]> = data[8..]
        .chunks_exact(12)
        .map(|b| std::array::from_fn(|i| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())))
        .collect();
    let (c, guides) = all.split_at(w * h);
    let (a, n) = guides.split_at(w * h);
    assert!(all.iter().flatten().all(|x| x.is_finite()));
    // A complete round on identical input warms the plan. Time only the second
    // pass, including detection, packing, reconstruction and the transmission pass.
    let controls = [
        ("full", false, 6, Guides::Prefilter),
        ("packed", true, 6, Guides::Prefilter),
        ("balanced_guides", true, 6, Guides::BalancedPrefilter),
        ("high", true, 6, Guides::Noisy),
        ("balanced", true, 5, Guides::Noisy),
        ("fast", true, 4, Guides::Noisy),
        ("fast_guides", true, 4, Guides::Prefilter),
    ];
    let candidates = [
        ("albedo", true, 6, Guides::BalancedAlbedo),
        ("clean_probe", true, 6, Guides::Clean),
        ("local", true, 6, Guides::Clean),
        ("soft", true, 6, Guides::Clean),
    ];
    let arms = if local { &candidates[..] } else { &controls[..] };
    for &(label, crop, q, g) in arms {
        for warm in [true, false] {
            let start = std::time::Instant::now();
            let (rgb, width) = if crop {
                let band = still_band::Band::detect(w, h, 16, c, a, n)
                    .expect("no eligible band, do not substitute a different filter");
                let pw = band.packed_width();
                let scale = crate::denoiser::oidn_autoexposure(w, h, c);
                assert!(d.api.oidnSetFilterFloat.is_some() && (1e-6..=1e6).contains(&scale));
                let key = (pw, h, q, g, true, true, Some(1.0_f32.to_bits()));
                let mut aa = band.pack(a, 1.);
                let mut nn = band.pack(n, 1.);
                if label == "local" || label == "soft" {
                    joint_guides::smooth(pw, &mut aa, &mut nn, if label == "local" { 16. } else { 4. });
                }
                let packed = unsafe { run(&mut d, false, key, &band.pack(c, scale), Some(&aa), Some(&nn)) }
                    .expect("packed CPU filter");
                (band.expand(&packed, scale), pw)
            } else {
                let key = (w, h, q, g, true, true, None);
                (
                    unsafe { run(&mut d, false, key, c, Some(a), Some(n)) }.expect("full CPU filter"),
                    w,
                )
            };
            let result = if transmissive {
                crate::pathtracer::glass_resolve(&rgb, w)
            } else {
                rgb
            };
            let ms = start.elapsed().as_secs_f64() * 1e3;
            assert!(result.len() == w * h && result.iter().flatten().all(|x| x.is_finite()));
            if !warm {
                let mut f = std::io::BufWriter::new(std::fs::File::create(dest.join(format!("{label}.f32"))).unwrap());
                for x in result.iter().flatten() {
                    f.write_all(&x.to_le_bytes()).unwrap();
                }
                f.flush().unwrap();
                println!("{label},{width},{q},{ms:.5}");
            }
        }
    }
}

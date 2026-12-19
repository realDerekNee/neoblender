// Run in a separate process with NB_PHYSICS_REFERENCE=1 so there is no
// test-time environment mutation or switch racing with the renderer.
use super::*;

fn closure(m: &Material, wi: [f32; 3]) -> Closure {
    let mat = MatInfo {
        m: m.clone(),
        emission: [0.; 3],
        transparency: 0.,
        bump: None,
        has_proc: false,
        maps: None,
    };
    let n = [0., 0., 1.];
    build_closure(
        &mat,
        m.base_color,
        m.roughness,
        m.metallic,
        [0.; 3],
        n,
        n,
        wi,
        false,
        0.,
        None,
    )
}

fn direction(mu: f32, phi: f32) -> [f32; 3] {
    let r = (1. - mu * mu).sqrt();
    [r * phi.cos(), r * phi.sin(), mu]
}

#[test]
#[ignore = "NB_PHYSICS_REFERENCE=1"]
fn physics_reflection_sweep() {
    assert!(physics_reference());
    let mut worst = 0.0_f32;
    let mut pairs = 0;
    for roughness in [0.24, 0.59, 0.93] {
        for (metallic, transmission, clearcoat) in [
            (1., 0., 0.),
            (0., 0., 1.),
            (0., 0., 0.),
            (0., 1., 0.),
            (0.43, 0.3, 0.72),
        ] {
            let m = Material {
                base_color: [0.17, 0.51, 0.96],
                ior: 1.47,
                roughness,
                metallic,
                transmission,
                clearcoat,
                clearcoat_roughness: 0.43,
                ..Default::default()
            };
            for a in [0.07, 0.26, 0.60, 0.99] {
                let wi = direction(a, 0.22);
                for b in [0.1, 0.3, 0.83, 1.] {
                    for phi in [0.39, 2.27, 3.07] {
                        let wo = direction(b, phi);
                        let f = eval_closure(&closure(&m, wi), wi, wo).0;
                        let g = eval_closure(&closure(&m, wo), wo, wi).0;
                        for (x, y) in f.into_iter().zip(g) {
                            let (x, y) = (x / b, y / a);
                            assert!(x.is_finite() && y.is_finite() && x >= 0. && y >= 0.);
                            worst = worst.max(2. * (x - y).abs() / (x + y).max(1e-8));
                        }
                        pairs += 1;
                    }
                }
            }
        }
    }
    println!("{pairs} pairs, max relative difference {:.7}%", 100. * worst);
    assert!(worst <= 0.001);
}

fn radical_inverse(mut index: u32, base: u32) -> f32 {
    let mut value = 0.;
    let mut weight = 1.;
    while index > 0 {
        weight /= base as f32;
        value += weight * (index % base) as f32;
        index /= base;
    }
    value
}

#[test]
#[ignore = "NB_PHYSICS_REFERENCE=1"]
fn physics_furnace_sample_measure() {
    assert!(physics_reference());
    // Integrate one surface encounter, including rejected samples as zero.
    // Rendering a thick slab would conflate this with path depth.
    let mut worst = 0.0_f64;
    for (metallic, transmission, clearcoat, roughness) in [
        (1., 0., 0., 0.68),
        (1., 0., 0., 1.),
        (0., 1., 0., 0.51),
        (0., 1., 0., 0.94),
        (0., 0., 0., 0.63),
        (0., 0., 1., 0.42),
        (0., 0., 0.5, 0.54),
    ] {
        let m = Material {
            base_color: [1.; 3],
            ior: 1.5,
            roughness,
            metallic,
            transmission,
            clearcoat,
            clearcoat_roughness: 0.32,
            ..Default::default()
        };
        for mu in [0.19, 0.7, 1.] {
            let wi = direction(mu, 0.);
            let c = closure(&m, wi);
            let mut sum = 0.;
            const N: u32 = 16384;
            for i in 1..=N {
                let u = [2, 3, 5, 7].map(|b| radical_inverse(i, b));
                if let Some((_, value, pdf, _)) = sample_closure(&c, wi, u, None) {
                    assert!(pdf.is_finite() && pdf > 0.);
                    sum += f64::from(avg(value) / pdf);
                }
            }
            let mean = sum / f64::from(N);
            println!("metal={metallic} trans={transmission} coat={clearcoat} r={roughness} mu={mu} R+T={mean:.6}");
            assert!(mean.is_finite());
            worst = worst.max((mean - 1.).abs());
        }
    }
    assert!(worst <= 0.01, "worst normalized furnace error {worst}");
}

#[test]
fn physics_additive_multiscatter_includes_two_encounters() {
    // Sum the repeated encounters as separate paths instead of using
    // the closed form. A white furnace alone misses this color error.
    for escape in [0.18_f32, 0.5, 0.85, 1.] {
        for tint in [0., 0.04, 0.25, 0.72, 1.] {
            let mut throughput = tint;
            let mut returned = 0.;
            for _ in 0..160 {
                throughput *= tint;
                returned += escape * throughput;
                throughput *= 1. - escape;
            }
            assert!((super::multi_tint(tint, escape) - returned).abs() < 2e-6);
        }
    }
}

#[test]
#[ignore = "NB_PHYSICS_REFERENCE=1"]
fn physics_rough_glass_splits_recovered_power() {
    assert!(physics_reference());
    for eta in [1.17, 1.5, 2.0] {
        let m = Material {
            ior: eta,
            base_color: [0.2, 0.4, 0.8],
            transmission: 1.,
            roughness: 0.94,
            ..Default::default()
        };
        let wi = direction(0.71, 0.);
        let c = closure(&m, wi);
        let l = c.lobes[0];
        assert!(l.kind == LobeKind::Glass);
        let reverse = Lobe { eta: 1. / eta, ..l };
        let (x, ax, fx) = glass_escape(&l, residual_energy(&l, 1.).1);
        let (y, ay, fy) = glass_escape(&reverse, residual_energy(&reverse, 1.).1);
        assert!(x > 0. && y > 0.);
        assert!((x + y - 1.).abs() < 2e-5);
        assert!((ax - ay).abs() < 2e-5);
        assert!((fx - fy).abs() < 2e-5);
    }
}

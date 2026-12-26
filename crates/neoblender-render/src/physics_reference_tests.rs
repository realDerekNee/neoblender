// Run in a separate process with NB_PHYSICS_REFERENCE=1 so there is no
// test-time environment mutation or switch racing with the renderer.
use super::*;

fn closure(m: &Material, wi: [f32; 3]) -> Closure {
    closure_with_blur(m, wi, 0.)
}

fn closure_with_blur(m: &Material, wi: [f32; 3], blur: f32) -> Closure {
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
        blur,
        None,
    )
}

fn direction(mu: f32, phi: f32) -> [f32; 3] {
    let r = (1. - mu * mu).sqrt();
    [r * phi.cos(), r * phi.sin(), mu]
}

#[test]
fn shared_exit_layers_match_evaluating_lobes_individually() {
    use neoblender_ir::RayVisibility;
    let masks = [
        0,
        RayVisibility::GLOSSY,
        RayVisibility::DIFFUSE,
        RayVisibility::TRANSMISSION,
    ];
    for roughness in [0., 0.005, 0.03, 0.2, 0.55, 0.98] {
        for (metallic, transmission, clearcoat) in [(0., 0., 0.), (0., 0., 0.8), (0.24, 0.2, 0.6), (1., 0., 1.)] {
            let material = Material {
                base_color: [0.02, 0.75, 0.1],
                roughness,
                metallic,
                transmission,
                ior: 1.53,
                clearcoat,
                clearcoat_roughness: roughness * 0.75,
                ..Default::default()
            };
            for blur in [0., 0.23] {
                for mu in [0.01, 0.21, 0.65, 1.] {
                    let wi = direction(mu, 0.1);
                    let mut c = closure_with_blur(&material, wi, blur);
                    assert!(c.sw_sum > 0.);
                    // Perturb each normal separately. Hidden lobes and
                    // lobes seen from the back cannot supply a cached value.
                    for (i, l) in c.lobes.iter_mut().enumerate() {
                        l.n = direction(0.76 + i as f32 * 0.05, 1.2 * i as f32);
                    }
                    for phi in [0., 1., 2., 3., 4., 5.] {
                        for z in [-0.6, -0.01, 0., 0.025, 0.5, 1.] {
                            let wo = direction(z, phi);
                            let trans = dot(c.ng, wo) < 0.;
                            for hidden in masks {
                                let (f, p) = if hidden == 0 {
                                    eval_closure(&c, wi, wo)
                                } else {
                                    eval_closure_masked(&c, wi, wo, hidden)
                                };
                                let mut value = [0.; 3];
                                let mut density = 0.;
                                for l in c.lobes.iter().filter(|l| lobe_ray(l.kind, trans) & hidden == 0) {
                                    let (v, d) = compensated_lobe(&c, l, wi, wo, trans);
                                    value = add(value, v);
                                    density += l.sw * d;
                                }
                                assert_eq!(f.map(f32::to_bits), value.map(f32::to_bits));
                                assert_eq!(p.to_bits(), (density / c.sw_sum).to_bits());
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn only_glass_transmits_in_a_layered_material() {
    let mat = Material {
        metallic: 0.25,
        clearcoat: 0.6,
        clearcoat_roughness: 0.3,
        transmission: 0.45,
        roughness: 0.4,
        ior: 1.5,
        ..Material::default()
    };
    let wi = [0., 0., 1.];
    let wo = neg(wi);
    let c = closure(&mat, wi);
    assert_eq!(c.lobes.len(), MAX_LOBES);
    let glass = c.lobes.iter().find(|l| l.kind == LobeKind::Glass).unwrap();
    let (f, p) = compensated_lobe(&c, glass, wi, wo, true);
    assert!(p > 0. && maxc(f) > 0.);
    assert_eq!(eval_closure(&c, wi, wo), (f, glass.sw * p / c.sw_sum));
    assert_eq!(
        eval_closure_masked(&c, wi, wo, neoblender_ir::RayVisibility::TRANSMISSION),
        ([0.; 3], 0.)
    );
    // A smooth normal may face away from an otherwise valid reflection.
    for l in &c.lobes {
        let tilted = Lobe {
            n: normalize([1., 0., 0.1]),
            ..*l
        };
        let away = normalize([-1., 0., 0.1]);
        assert_eq!(compensated_lobe(&c, &tilted, wi, away, false), ([0.; 3], 0.));
    }
}

#[test]
fn incident_loss_matches_integrals_after_normal_adjustment_and_blur() {
    for rough in [0., 0.009, 0.01, 0.011, 0.25, 0.85, 1.] {
        for ior in [0.75, 1., 1.6, 2.4] {
            let m = Material {
                metallic: 0.25,
                transmission: 0.35,
                clearcoat: 0.5,
                clearcoat_roughness: rough,
                roughness: rough,
                ior,
                ..Material::default()
            };
            let mat = MatInfo {
                m,
                emission: [0.; 3],
                transparency: 0.,
                bump: None,
                has_proc: false,
                maps: None,
            };
            for mu in [0.001, 0.15, 0.5, 1.] {
                let wi = direction(mu, 0.);
                for back in [false, true] {
                    let c = build_closure(
                        &mat,
                        [0.7; 3],
                        rough,
                        mat.m.metallic,
                        [0.; 3],
                        normalize([-0.4, 0.2, 1.]),
                        [0., 0., 1.],
                        wi,
                        back,
                        0.45,
                        None,
                    );
                    assert!(!c.lobes.is_empty());
                    for l in &c.lobes {
                        let expected = if c.reciprocal {
                            residual_energy(l, dot(l.n, wi).max(0.))
                        } else {
                            (0., 0.)
                        };
                        assert_eq!(l.incident_loss, expected, "rough={rough} ior={ior} mu={mu} back={back}");
                    }
                }
            }
        }
    }
}

#[test]
fn glossy_filter_keeps_intrinsic_layer_energy() {
    let mat = Material {
        metallic: 0.35,
        transmission: 0.4,
        clearcoat: 0.7,
        clearcoat_roughness: 0.2,
        roughness: 0.25,
        ior: 1.6,
        ..Material::default()
    };
    let wi = direction(0.6, 0.);
    let wo = direction(0.3, 1.);
    let sharp = closure(&mat, wi);
    let blurred = closure_with_blur(&mat, wi, 0.45);
    assert_eq!((sharp.lobes.len(), blurred.lobes.len()), (5, 5));
    for (a, b) in sharp.lobes.iter().zip(&blurred.lobes) {
        if a.kind != LobeKind::Diffuse {
            assert!(b.alpha > a.alpha);
            assert_eq!(a.intrinsic, b.intrinsic);
            assert_eq!(residual_energy(a, wi[2]), residual_energy(b, wi[2]));
        }
        assert_eq!(exit_layer(&sharp, a.kind, wo), exit_layer(&blurred, b.kind, wo));
        if a.kind == LobeKind::Glass {
            assert_eq!(glass_gain(a, wi, neg(wo)), glass_gain(b, wi, neg(wo)));
        }
    }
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

#[test]
#[ignore = "NB_PHYSICS_REFERENCE=1"]
fn physics_coat_preserves_substrate_interface() {
    assert!(physics_reference());
    let wi = direction(0.8, 0.);
    for clearcoat in [0.25, 1.] {
        let m = Material {
            base_color: [1.; 3],
            ior: 2.,
            roughness: 0.24,
            clearcoat,
            clearcoat_roughness: 0.37,
            ..Default::default()
        };
        let c = closure(&m, wi);
        let lobes = c.lobes.as_slice();
        let coat = lobes.iter().find(|l| l.kind == LobeKind::Coat).unwrap();
        let spec = lobes.iter().find(|l| l.kind == LobeKind::Spec).unwrap();
        let diffuse = lobes.iter().find(|l| l.kind == LobeKind::Diffuse).unwrap();
        let t = |mu| 1. - clearcoat * layer_reflection(coat.alpha, mu, coat.eta);
        let d = |mu| {
            let blocked = super::coat::loss(spec.alpha, mu, spec.eta, coat.alpha).0;
            t(mu) * (1. - layer_reflection(spec.alpha, mu, spec.eta)) + clearcoat * blocked
        };
        assert!((spec.weight[0] - t(wi[2])).abs() < 2e-6);
        assert!((diffuse.weight[0] - d(wi[2])).abs() < 2e-6);
        let mean = (0..16).map(|i| d(((i as f32 + 0.5) / 16.).sqrt())).sum::<f32>() / 16.;
        for mu in [0.13, 0.8, 1.] {
            let wo = direction(mu, std::f32::consts::PI);
            let spec_w = spec.weight[0] * exit_layer(&c, LobeKind::Spec, wo);
            assert!((spec_w - t(wi[2]).min(t(mu))).abs() < 2e-6);
            assert!((exit_layer(&c, LobeKind::Diffuse, wo) * mean - d(mu)).abs() < 2e-6);
        }
    }
}

#[test]
#[ignore = "NB_PHYSICS_REFERENCE=1"]
fn physics_coat_furnace_smooth_over_rough() {
    assert!(physics_reference());
    // Grazing incidence on a smooth coat over a rough substrate traps
    // a measurable share of the substrate's wide-angle reflection.
    let m = Material {
        base_color: [1.; 3],
        ior: 2.,
        roughness: 0.3,
        clearcoat: 1.,
        clearcoat_roughness: 0.,
        ..Default::default()
    };
    for mu in [0.19, 0.3, 0.7] {
        let wi = direction(mu, 0.);
        let c = closure(&m, wi);
        const N: u32 = 32768;
        let mut sum = 0.;
        for i in 1..=N {
            let u = [2, 3, 5, 7].map(|b| radical_inverse(i, b));
            if let Some((_, value, pdf, _)) = sample_closure(&c, wi, u, None) {
                sum += f64::from(avg(value) / pdf);
            }
        }
        let mean = sum / f64::from(N);
        assert!((mean - 1.).abs() <= 0.01, "mu={mu} normalized furnace={mean}");
    }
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
        // Reverse both directions and the surface normal. For radiance
        // transport reciprocity includes a factor eta^2 on transmission.
        let mut back = Lobe {
            eta: 1. / eta,
            n: neg(l.n),
            ..l
        };
        let mut traversed = 0;
        for i in 1..=1024 {
            let wo = neg(direction(radical_inverse(i, 2), 2. * PI * radical_inverse(i, 3)));
            let (f, _) = compensated_lobe(&c, &l, wi, wo, true);
            // The reversed closure has a different incident ray.
            back.incident_loss = residual_energy(&back, dot(back.n, wo).max(0.));
            let (g, _) = compensated_lobe(&c, &back, wo, wi, true);
            for (x, y) in f.into_iter().zip(g) {
                let x = x / -wo[2];
                let y = y * eta * eta / wi[2];
                assert!(x.is_finite() && y.is_finite());
                if x > 0. {
                    traversed += 1;
                }
                assert!((x - y).abs() < 0.001 * x.max(y) + 1e-5, "{x} vs {y}");
            }
        }
        assert!(traversed > 32);
    }
}

#[test]
#[ignore = "NB_PHYSICS_REFERENCE=1"]
fn physics_two_sided_rough_glass_power() {
    assert!(physics_reference());
    // Two independent, uniformly lit half-spaces. An all-white environment
    // alone cannot expose an incorrect reflection/transmission split.
    let mut worst = 0_f64;
    for eta in [1.17, 1.5, 2.] {
        for roughness in [0.78, 0.94] {
            let m = Material {
                ior: eta,
                base_color: [1.; 3],
                transmission: 1.,
                roughness,
                ..Default::default()
            };
            for mu in [0.25, 0.71, 1.] {
                let wi = direction(mu, 0.);
                let c = closure(&m, wi);
                let (mut r, mut t) = (0., 0.);
                const N: u32 = 65536;
                for i in 1..=N {
                    let u = [2, 3, 5, 7].map(|b| radical_inverse(i, b));
                    if let Some((_, value, pdf, label)) = sample_closure(&c, wi, u, None) {
                        let v = f64::from(avg(value) / pdf) / f64::from(N);
                        if label == Label::Transmit {
                            t += v;
                        } else {
                            r += v;
                        }
                    }
                }
                worst = worst.max((r + t - 1.).abs());
                println!("glass r={roughness} eta={eta} mu={mu} R={r:.6} T={t:.6}");
                if eta == 1.5 && roughness == 0.94 && mu == 1. {
                    // Independent normal-incidence, projected-solid-angle
                    // quadrature of GGX: R_ss/(R_ss+T_ss) = 0.01683.
                    assert!((r - 0.01683).abs() < 0.0007);
                }
            }
        }
    }
    assert!(worst < 0.01, "maximum furnace error: {worst}");
}

#[test]
#[ignore = "NB_PHYSICS_REFERENCE=1"]
fn physics_delta_glass_has_mass_and_no_continuous_density() {
    assert!(physics_reference());
    let mat = Material {
        base_color: [1.; 3],
        transmission: 1.,
        roughness: 0.,
        ior: 1.5,
        ..Default::default()
    };
    let wi = direction(0.8, 0.);
    let c = closure(&mat, wi);
    let (fr, ct) = fresnel_dielectric(wi[2], 1.5);
    for (p, label, z, mass) in [(0., Label::Mirror, 0.8, fr), (0.9, Label::Refract, -ct, 1. - fr)] {
        let (wo, f, pdf, kind) = sample_closure(&c, wi, [0., 0.3, 0.7, p], None).unwrap();
        assert!(kind == label);
        assert!((pdf - mass).abs() < 1e-6);
        assert!((wo[2] - z).abs() < 1e-6);
        assert!((avg(f) / pdf - 1.).abs() < 1e-6);
        assert_eq!(eval_closure(&c, wi, wo), ([0.; 3], 0.));
    }
    let mut internal = c;
    internal.lobes[0].eta = 1. / 1.5;
    let (wo, _, pdf, kind) = sample_closure(&internal, direction(0.1, 0.), [0.99; 4], None).unwrap();
    assert!(kind == Label::Mirror && wo[2] > 0. && pdf == 1.);
}

#[test]
#[ignore = "NB_PHYSICS_REFERENCE=1"]
fn physics_delta_coat_removes_only_its_reflected_mass() {
    assert!(physics_reference());
    let m = Material {
        base_color: [1.; 3],
        roughness: 0.,
        clearcoat: 1.,
        clearcoat_roughness: 0.,
        ior: 2.,
        ..Default::default()
    };
    for mu in [0.001, 0.03, 0.7, 1.] {
        let wi = direction(mu, 0.);
        let c = closure(&m, wi);
        let coat = fresnel_dielectric(mu, COAT_IOR).0;
        let spec = fresnel_dielectric(mu, m.ior).0;
        assert_eq!(c.lobes.len(), 3);
        assert!((c.lobes[0].sw - coat).abs() < 2e-6);
        assert!((c.lobes[1].sw - (1. - coat) * spec).abs() < 2e-6);
        assert!((c.lobes[2].weight[0] - (1. - coat) * (1. - spec)).abs() < 2e-6);
    }
}

#[test]
#[ignore = "NB_PHYSICS_REFERENCE=1"]
fn physics_conductor_spectral_balance() {
    assert!(physics_reference());
    assert!(conductor::data().iter().all(|v| v.is_finite() && *v > 0.));
    let mut worst = 0_f32;
    for roughness in [0.46, 0.78, 0.94, 1.] {
        let m = Material {
            base_color: [0.22, 0.42, 0.71],
            roughness,
            metallic: 1.,
            ..Default::default()
        };
        for mu in [0.2, 0.7, 1.] {
            let wi = direction(mu, 0.);
            let c = closure(&m, wi);
            let l = c.lobes[0];
            let fss = m.base_color.map(|v| v + (1. - v) / 21.);
            let goal = energy_multiplier(l.alpha, mu, fss);
            let mut raw = [0_f64; 3];
            let mut balanced = [0_f64; 3];
            const N: u32 = 32768;
            for i in 1..=N {
                let h = sample_vndf(wi, l.alpha, radical_inverse(i, 2), radical_inverse(i, 3));
                let wo = sub(scale(h, 2. * dot(wi, h)), wi);
                if wo[2] <= 0. {
                    continue;
                }
                let (f, pdf) = eval_lobe(&l, wi, wo, false);
                let (g, _) = compensated_lobe(&c, &l, wi, wo, false);
                for k in 0..3 {
                    raw[k] += (f[k] / pdf) as f64;
                    balanced[k] += (g[k] / pdf) as f64;
                }
            }
            for k in 0..3 {
                let err = (balanced[k] / raw[k] / f64::from(goal[k]) - 1.).abs();
                worst = worst.max(err as f32);
            }
        }
    }
    println!("maximum conductor integral relative error = {worst}");
    assert!(worst < 0.02);
}

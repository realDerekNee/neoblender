//! Forward discrete probability, conditional density on the panel and MIS on a returned ray.
//! Exercise the actual light builder, sampling and evaluation. No camera or golden pixels.
use super::*;

fn rig(count: usize) -> Scene {
    let mut s = Scene::new();
    s.environment.preset = neoblender_ir::EnvPreset::Solid;
    for i in 0..count {
        let t = i as f64 * 2.399963;
        let h = 1.25 + (i % 5) as f64 * 0.64;
        let (x, y) = (1.7 * t.cos(), 1.9 * t.sin());
        let width = if i % 7 == 0 { 0.004 } else { 0.38 };
        s.lights.push(neoblender_ir::Light {
            id: format!("area{i}"),
            color: [0.15 + 0.1 * (i % 8) as f32, 0.35, 0.74],
            energy: 0.6 + (i % 3) as f32,
            kind: LightKind::Area {
                position: [x, y, h],
                target: [x, y, 0.],
                size: [width, width],
            },
        });
    }
    s
}

#[test]
fn physics_many_inverse_cdf() {
    for n in [16, 17, 31, 64, 97, 257] {
        let scene = rig(n);
        let env = cached_env_map(&scene.environment);
        let ls = build_lights(&scene, &[], 2., &[], &env);
        let p = [0.72, -0.21, 0.12];
        let samples = 8192;
        let mut hist = vec![0; n];
        let mut max_pdf = 0f32;
        for j in 0..samples {
            let (i, q) = select_light(&ls, p, (j as f32 + 0.5) / samples as f32).unwrap();
            hist[i] += 1;
            let rev = light_sel_pdf(&ls, p, i);
            max_pdf = max_pdf.max((q - rev).abs());
        }
        let mut total = 0.;
        let mut discrepancy = 0f32;
        for (i, &m) in hist.iter().enumerate() {
            let rev = light_sel_pdf(&ls, p, i);
            total += rev;
            discrepancy = discrepancy.max((m as f32 - samples as f32 * rev).abs());
        }
        println!("selection n={n} sum={total} hit_delta={max_pdf} max_count_error={discrepancy}");
        assert!((total - 1.).abs() < 3e-6 && max_pdf < 1e-6 && discrepancy < 1.02);
    }
}

#[test]
fn physics_many_rect_and_mis() {
    let scene = rig(37);
    let env = cached_env_map(&scene.environment);
    let ls = build_lights(&scene, &[], 2., &[], &env);
    let p = [-0.24, 0.32, 0.17];
    let mut max_pdf = 0f32;
    let mut max_mis = 0f32;
    let mut max_mass = 0f32;
    // Integrate dOmega/pdf on a stratified panel. For unit radiance this
    // must give the rectangle's area when mapped back using the Jacobian.
    for (i, panel) in ls.analytic.iter().enumerate() {
        let LightShape::Rect { c, u, v, lu, lv, n } = panel.shape else {
            unreachable!()
        };
        let mut area = 0.;
        let side = 32;
        for j in 0..side {
            for k in 0..side {
                let (q, pdf) = rect_sample(
                    p,
                    c,
                    u,
                    lu,
                    v,
                    lv,
                    RectQuery::Draw((j as f32 + 0.5) / side as f32, (k as f32 + 0.5) / side as f32),
                );
                let wo = normalize(sub(q, p));
                let through = add(p, scale(wo, 0.25));
                let t = rect_intersect(through, wo, c, u, v, lu, lv, n).unwrap();
                let hit = add(through, scale(wo, t));
                let rev = rect_sample(p, c, u, lu, v, lv, RectQuery::Hit(hit)).1;
                assert!(pdf.is_finite() && pdf > 0. && rev.is_finite() && rev > 0.);
                max_pdf = max_pdf.max((rev / pdf - 1.).abs());
                area += dot(sub(q, p), sub(q, p)) / (-dot(wo, n) * pdf);
                let ps = light_sel_pdf(&ls, p, i);
                let bsdf = wo[2] / PI;
                let sum = power_heuristic(ps * pdf, bsdf) + power_heuristic(bsdf, ps * rev);
                max_mis = max_mis.max((1. - sum).abs());
            }
        }
        max_mass = max_mass.max((area / (lu * lv * (side * side) as f32) - 1.).abs());
    }
    println!(
        "conditional hits={} area_delta={max_mass} pdf_delta={max_pdf} mis_delta={max_mis}",
        37 * 32 * 32
    );
    assert!(max_mass < 0.001 && max_pdf < 3e-6 && max_mis < 1e-6);
}

#[test]
fn physics_many_power_distance_and_support() {
    // Equal size and colour. Relative weights are 1, 4, 1/4, 1/2 and 0.
    // The last case must retain nonzero proposal support after mixing.
    let mut scene = rig(139);
    for (i, l) in scene.lights.iter_mut().enumerate().take(5) {
        let h = if i == 2 { 4.0 } else { 2.0 };
        l.color = [1.; 3];
        l.energy = if i == 1 { 4. } else { 1. };
        l.kind = LightKind::Area {
            position: [0., 0., h],
            target: match i {
                3 => [3f64.sqrt(), 0., h - 1.],
                4 => [0., 0., h + 1.],
                _ => [0.; 3],
            },
            size: [0.2; 2],
        };
    }
    scene.lights[20].kind = LightKind::Point {
        position: [0., 1., 1.],
        radius: 0.01,
    };
    let env = cached_env_map(&scene.environment);
    let ls = build_lights(&scene, &[], 2., &[], &env);
    let p = [0.; 3];
    let weight = panel_weight(&ls, p, 0);
    for (i, ratio) in [1., 4., 0.25, 0.5, 0.].iter().enumerate() {
        assert!((panel_weight(&ls, p, i) / weight - ratio).abs() < 1e-5);
    }
    let mut integral = 0.;
    let mut start = 0.;
    for i in 0..ls.sel_pdf.len() {
        let q = light_sel_pdf(&ls, p, i);
        assert!(q > 0. && q.is_finite());
        let (j, forward) = select_light(&ls, p, start + q * 0.5).unwrap();
        assert_eq!(j, i);
        assert_eq!(q, forward);
        // Exact quadrature of a nonconstant integrand over every CDF interval.
        let f = (i + 1) as f64;
        integral += f64::from(q) * (f / f64::from(forward));
        start += q;
        if (i + 1) % PANEL_BLOCK == 0 || i + 1 == ls.sel_pdf.len() {
            assert!((start - ls.sel_cdf[i + 1]).abs() < 2e-6);
        }
    }
    assert!((integral - (139. * 140. / 2.)).abs() < 1e-8);
    println!("mixed rig: integral={integral}, total={start}");
}

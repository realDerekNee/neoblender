//! `shot(..., balance=)`: a light balance over the preset's lights, the same table the light sheet (`--lights`)
//! shows. The top-lit balance's overhead light is dormant: absent from the preset's own look, on with
//! `balance="top"`, and in a light-sheet capture (every light on) with each balance's gains on that capture.
use neoblender_dsl::SceneSession;
use neoblender_kernel::shot;

const PHONE: &str = "units(\"m\")\nbody = box(0.07, 0.008, 0.15) | bevel(0.004, sel=\"all\", segs=4) | ground() \
                     | material(\"satin_titanium\")\n";

fn lights(src: &str, capture: bool) -> (SceneSession, Vec<(String, f32, [f32; 3])>) {
    let mut s = SceneSession::new();
    s.set_shot_capture(capture);
    s.eval_script(src, true).unwrap();
    let l = s
        .scene
        .lights
        .iter()
        .map(|l| (l.id.clone(), l.energy, l.color))
        .collect();
    (s, l)
}

fn energy(l: &[(String, f32, [f32; 3])], id: &str) -> Option<f32> {
    l.iter().find(|x| x.0 == id).map(|x| x.1)
}

#[test]
fn the_overhead_light_is_only_there_when_a_balance_or_a_capture_asks() {
    let (_, own) = lights(&format!("{PHONE}shot(\"hero_dark\", subject=body)\n"), false);
    assert!(energy(&own, "shot_over").is_none(), "{own:?}");
    let key = energy(&own, "shot_key").unwrap();

    let (_, top) = lights(
        &format!("{PHONE}shot(\"hero_dark\", subject=body, balance=\"top lit\")\n"),
        false,
    );
    assert!(energy(&top, "shot_over").unwrap() > 0.0, "{top:?}");
    let strip = energy(&own, "shot_strip_l").unwrap();
    assert!(
        (energy(&top, "shot_strip_l").unwrap() - 0.15 * strip).abs() < 1e-3 * strip,
        "{top:?}"
    );
    // Lights the balance turns off are not in the scene at all.
    assert!(
        energy(&top, "shot_kicker").is_none() && energy(&top, "shot_key").is_none(),
        "{top:?}"
    );
    let (_, low) = lights(
        &format!("{PHONE}shot(\"hero_dark\", subject=body, balance=\"low key\")\n"),
        false,
    );
    assert!(
        energy(&low, "shot_side").unwrap() > 0.0 && energy(&low, "shot_over").is_none(),
        "{low:?}"
    );

    // The capture has every light at its preset power and ignores balance=.
    let (s, cap) = lights(
        &format!("{PHONE}shot(\"hero_dark\", subject=body, balance=\"top\")\n"),
        true,
    );
    assert!((energy(&cap, "shot_key").unwrap() - key).abs() < 1e-3 * key, "{cap:?}");
    assert!(
        energy(&cap, "shot_over").unwrap() > 0.0
            && energy(&cap, "shot_side").unwrap() > 0.0
            && energy(&cap, "shot_kicker").is_some(),
        "{cap:?}"
    );
    let specs = s.shot_specs();
    let as_lit = shot::balance_gains(&specs[0], shot::balance("as lit").unwrap());
    assert_eq!(as_lit["shot_over"], [0.0; 3]);
    assert_eq!(as_lit["shot_key"], [1.0; 3]);
    let top = shot::balance_gains(&specs[0], shot::balance("top").unwrap());
    assert_eq!(top["shot_over"], [1.5; 3]);
    assert_eq!(top["shot_side"], [0.0; 3]);
    assert_eq!(top["shot_kicker"], [0.0; 3]);
}

#[test]
fn a_warm_balance_tints_without_colours_above_one() {
    let (_, warm) = lights(
        &format!("{PHONE}shot(\"hero_dark\", subject=body, balance=\"warm\")\n"),
        false,
    );
    let key = warm.iter().find(|x| x.0 == "shot_key").unwrap();
    assert!(key.2[0] > key.2[2] && key.2.iter().all(|c| *c <= 1.0), "{key:?}");
}

#[test]
fn balance_names_are_forgiving_and_unknown_ones_list_the_rest() {
    assert_eq!(shot::balance("Low-Key").unwrap().name, "low_key");
    assert_eq!(shot::balance("rim").unwrap().name, "edges");
    let mut s = SceneSession::new();
    let e = s
        .eval_script(
            &format!("{PHONE}shot(\"hero_dark\", subject=body, balance=\"sunset\")\n"),
            true,
        )
        .unwrap_err();
    assert!(e.contains("balance") && e.contains("top"), "{e}");
}

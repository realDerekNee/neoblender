//! `light_rig(...)` and lights placed by effect (`highlight=` / `direct=` / `shadow=`) through the DSL.

use neoblender_dsl::SceneSession;
use neoblender_ir::{Light, LightKind, Vec3};
use neoblender_kernel::{camera_side_frame, evaluate_frame, irradiance_from_power};
use std::f64::consts::PI;

fn eval(src: &str) -> SceneSession {
    let mut s = SceneSession::new();
    s.eval_script(src, true).unwrap_or_else(|e| panic!("{e}\n{src}"));
    s
}

fn ids(s: &SceneSession) -> Vec<&str> {
    s.scene.lights.iter().map(|l| l.id.as_str()).collect()
}

fn light<'a>(s: &'a SceneSession, id: &str) -> &'a Light {
    let all: Vec<&Light> = s.scene.lights.iter().filter(|l| l.id == id).collect();
    assert_eq!(all.len(), 1, "exactly one light '{id}' in {:?}", ids(s));
    all[0]
}

fn pos_of(l: &Light) -> Vec3 {
    match l.kind {
        LightKind::Area { position, .. } | LightKind::Spot { position, .. } | LightKind::Point { position, .. } => {
            Vec3::from_array(position)
        }
        LightKind::Sun { .. } => panic!("sun has no position"),
    }
}

/// (azimuth toward camera-right, elevation, distance) of `p` around the box center of `subject`, seen from the
/// active camera at the start frame.
fn az_el(s: &SceneSession, subject: &str, p: Vec3) -> (f64, f64, f64) {
    let ev = evaluate_frame(&s.scene, s.scene.timeline.start_frame as f64);
    let c = ev.object_aabb[subject].center();
    let (toward, right) = camera_side_frame(c, Vec3::from_array(ev.camera_pos), Vec3::Z);
    let v = p - c;
    let h = Vec3::new(v.x, v.y, 0.0);
    (
        h.dot(right).atan2(h.dot(toward)).to_degrees(),
        v.z.atan2(h.length()).to_degrees(),
        v.length(),
    )
}

fn radius(s: &SceneSession, id: &str) -> f64 {
    evaluate_frame(&s.scene, 0.0).object_aabb[id].diagonal() * 0.5
}

const SET: &str = "floor = plane(10, 10)\nvase = cyl(0.3, 0.8) | ground() | mat(\"glossy_ceramic\")\n";

#[test]
fn rig_resolves_after_the_script_from_the_final_camera() {
    // The rig comes before the subject and the camera it depends on.
    let s = eval(&format!(
        "light_rig(vase)\n{SET}cam(\"hero\", pos=(0, -6, 1.5), target=(0, 0, 0.4))"
    ));
    assert_eq!(ids(&s), ["rig_key", "rig_fill", "rig_rim"]);
    let r = radius(&s, "vase");
    for (id, (waz, wel)) in [
        ("rig_key", (40.0, 35.0)),
        ("rig_fill", (-55.0, 10.0)),
        ("rig_rim", (-145.0, 25.0)),
    ] {
        let (az, el, d) = az_el(&s, "vase", pos_of(light(&s, id)));
        assert!((az - waz).abs() < 1e-9 && (el - wel).abs() < 1e-9, "{id}: {az} {el}");
        assert!((d - 3.0 * r).abs() < 1e-9, "{id}: {d}");
    }
    let LightKind::Area { size, target, .. } = light(&s, "rig_key").kind else {
        panic!()
    };
    let c = evaluate_frame(&s.scene, 0.0).object_aabb["vase"].center();
    assert!((Vec3::from_array(target) - c).length() < 1e-12);
    assert!(size[0] > 0.0 && size[0] == size[1]);
    // Area power from the key irradiance (3 W/m^2) on the axis (exact rectangle; ~P / (pi d^2) when small).
    let d = 3.0 * r;
    for (id, e) in [("rig_key", 3.0), ("rig_fill", 3.0 * 2f64.powf(-1.5))] {
        let l = light(&s, id);
        let got = irradiance_from_power(&l.kind, l.energy as f64, d);
        assert!((got - e).abs() < 1e-5 * e, "{id}: {got}");
        assert!(
            l.energy as f64 > e * PI * d * d,
            "a large softbox needs more than P = E pi d^2"
        );
    }
}

#[test]
fn reapplying_the_rig_replaces_its_lights() {
    let src = format!(
        "{SET}cam(\"hero\", pos=(0, -6, 1.5), target=(0, 0, 0.4))\nlight_area(\"practical\", pos=(2, 2, 2))\nlight_rig(vase)\nlight_rig(vase, roles=\"key\", side=\"left\")"
    );
    let mut s = eval(&src);
    assert_eq!(ids(&s), ["practical", "rig_key"]);
    assert!(pos_of(light(&s, "rig_key")).x < 0.0, "key on the camera's left");
    // A later turn re-applies it with every role: still one light per role.
    s.eval_script("light_rig(vase, roles=\"all\", type=\"spot\")", false)
        .unwrap();
    assert_eq!(
        ids(&s),
        ["practical", "rig_key", "rig_fill", "rig_rim", "rig_back", "rig_top"]
    );
    assert!(matches!(light(&s, "rig_top").kind, LightKind::Spot { .. }));
    // Two rigs live side by side under their own ids.
    s.eval_script("light_rig(floor, roles=\"top\", id=\"ground\")", false)
        .unwrap();
    assert!(ids(&s).contains(&"ground_top") && ids(&s).contains(&"rig_top"));
    // A plain light with a rig light's id replaces just that role.
    s.eval_script("light_area(\"rig_back\", pos=(0, 5, 3))", false).unwrap();
    assert_eq!(pos_of(light(&s, "rig_back")), Vec3::new(0.0, 5.0, 3.0));
    s.eval_script("cam(\"hero\", pos=(6, 0, 1.5), target=(0, 0, 0.4))", false)
        .unwrap();
    assert_eq!(
        pos_of(light(&s, "rig_back")),
        Vec3::new(0.0, 5.0, 3.0),
        "no longer managed"
    );
    let (az, _, _) = az_el(&s, "vase", pos_of(light(&s, "rig_key")));
    assert!(
        (az - 40.0).abs() < 1e-9,
        "the rest of the rig follows the new camera: {az}"
    );
}

#[test]
fn rig_follows_auto_framing_scale_and_later_turns() {
    let mut s = eval(&format!(
        "{SET}cam(\"hero\", frame=\"all\", angle=(-120, 20), fill=0.7)\nlight_rig(\"all\", roles=\"key,rim\")"
    ));
    let (az, el, d) = az_el(&s, "vase", pos_of(light(&s, "rig_key")));
    assert!((az - 40.0).abs() < 1e-9 && (el - 35.0).abs() < 1e-9, "{az} {el}");
    let e1 = light(&s, "rig_key").energy;
    // Next turn: the vase grows x10 and the camera moves; the rig follows both.
    s.eval_script(
        "vase = vase | scale(10)\ncam(\"hero\", frame=\"all\", angle=(60, 30), fill=0.7)",
        false,
    )
    .unwrap();
    let (az, el, d10) = az_el(&s, "vase", pos_of(light(&s, "rig_key")));
    assert!((az - 40.0).abs() < 1e-9 && (el - 35.0).abs() < 1e-9, "{az} {el}");
    assert!((d10 / d - 10.0).abs() < 1e-6, "{d10} vs {d}");
    assert!(
        (light(&s, "rig_key").energy / e1 - 100.0).abs() < 1e-2,
        "same irradiance at 10x the distance"
    );
}

#[test]
fn rig_options_and_errors() {
    let base = format!("{SET}cam(\"hero\", pos=(0, -6, 1.5), target=(0, 0, 0.4))\n");
    let s = eval(&format!(
        "{base}light_rig(vase, roles=[\"key\"], type=\"sun\", key=5, temp=3200)"
    ));
    let k = light(&s, "rig_key");
    assert!(matches!(k.kind, LightKind::Sun { angle_deg, .. } if angle_deg == 30.0));
    assert!(k.color[0] == 1.0 && k.color[2] < 0.5, "warm: {:?}", k.color);
    let lum = 0.2126 * k.color[0] as f64 + 0.7152 * k.color[1] as f64 + 0.0722 * k.color[2] as f64;
    assert!(
        (k.energy as f64 * lum - 5.0).abs() < 1e-4,
        "sun strength = irradiance / luminance"
    );
    let s = eval(&format!("{base}light_rig(vase, roles=\"key\", type=\"point\", dist=5)"));
    let (_, _, d) = az_el(&s, "vase", pos_of(light(&s, "rig_key")));
    assert!((d - 5.0 * radius(&s, "vase")).abs() < 1e-9);
    assert!((light(&s, "rig_key").energy as f64 - 3.0 * 4.0 * PI * d * d).abs() < 1e-2);

    let err = |src: &str| {
        let mut s = SceneSession::new();
        s.eval_script(src, true).unwrap_err()
    };
    let e = err(&format!("{base}light_rig(vase, roles=\"key,flil\")"));
    assert!(e.contains("unknown role 'flil' (did you mean 'fill'?)"), "{e}");
    let e = err(&format!("{base}light_rig(vase, rolse=\"key\")"));
    assert!(e.contains("unknown argument 'rolse' (did you mean 'roles'?)"), "{e}");
    let e = err(&format!("{base}light_rig(vase, side=\"up\")"));
    assert!(e.contains("side=\"up\""), "{e}");
    let e = err(&format!("{base}light_rig(vase, dist=0.5)"));
    assert!(e.contains("more than 1"), "{e}");
    let e = err(&format!("{base}light_rig(vase, temp=200)"));
    assert!(e.contains("Kelvin"), "{e}");
    // Resolution errors name the call's line; nothing is left behind.
    let e = err(&format!("{SET}light_rig(vase)"));
    assert_eq!(
        e,
        "L3: light_rig(id=\"rig\"): no camera: add cam(...) (anywhere in the script; lights resolve after it)"
    );
    let e = err(&format!("{base}light_rig(teapot)"));
    assert!(e.starts_with("L4: light_rig(id=\"rig\"): no object 'teapot'"), "{e}");
    let e = err(&format!("{base}light_rig(vase, cam=\"side\")"));
    assert!(e.contains("no camera 'side' (cameras: hero)"), "{e}");
    let mut s = eval(&base);
    let before = serde_json::to_string(&s.scene).unwrap();
    assert!(s.eval_script("light_rig(vase)\ndelete(vase)", false).is_err());
    assert_eq!(
        serde_json::to_string(&s.scene).unwrap(),
        before,
        "a failed turn changes nothing"
    );
    s.eval_script("light_rig(vase)", false).unwrap();
    let e = s.eval_script("hide(vase)", false).unwrap_err();
    assert!(e.contains("'vase' is hidden"), "{e}");
}

#[test]
fn highlight_direct_and_shadow_placement() {
    let base = "floor = plane(10, 10)\nball = sphere(0.5, segs=64) | ground() | mat(\"chrome\")\ncam(\"hero\", pos=(0, -6, 1.5), target=(0, 0, 0.5))\n";
    let eye = Vec3::new(0.0, -6.0, 1.5);
    let p = Vec3::new(-0.25, -0.3, 0.75); // roughly on the ball, up and to the left
    let s = eval(&format!(
        "{base}light_area(\"spec\", highlight=({}, {}, {}), dist=2, irradiance=4, size=(0.4, 0.4), color=#ffffff)",
        p.x, p.y, p.z
    ));
    let LightKind::Area { position, target, size } = light(&s, "spec").kind else {
        panic!()
    };
    let (pos, tgt) = (Vec3::from_array(position), Vec3::from_array(target));
    assert_eq!(size, [0.4, 0.4]);
    // The light's reflection about the sphere's normal at the hit goes to the camera.
    let n = (tgt - Vec3::new(0.0, 0.0, 0.5)).normalized();
    let (l, v) = ((pos - tgt).normalized(), (eye - tgt).normalized());
    assert!((-l).reflect(n).dot(v) > 0.9995, "{:?}", (-l).reflect(n));
    assert!(((pos - tgt).length() - 2.0).abs() < 1e-9);
    let spec = light(&s, "spec");
    assert!((irradiance_from_power(&spec.kind, spec.energy as f64, 2.0) - 4.0).abs() < 1e-5);
    assert!(
        (spec.energy as f64 / (4.0 * PI * 4.0) - 1.0).abs() < 0.02,
        "small light: ~E pi d^2"
    );
    // Direct: on the normal facing the camera's view of the ball's center.
    let s = eval(&format!("{base}light_spot(\"d\", direct=ball, dist=3)"));
    let LightKind::Spot { position, target, .. } = light(&s, "d").kind else {
        panic!()
    };
    let (pos, tgt) = (Vec3::from_array(position), Vec3::from_array(target));
    let n = (tgt - Vec3::new(0.0, 0.0, 0.5)).normalized();
    assert!((pos - tgt).normalized().dot(n) > 0.999 && ((pos - tgt).length() - 3.0).abs() < 1e-9);
    // Shadow of the ball on a floor point; a sun placed the same way shines along the same line.
    let s = eval(&format!(
        "{base}light_spot(\"sh\", shadow=(1, 0.6, 0), caster=ball, dist=5)\nlight_sun(\"sun\", shadow=(1, 0.6, 0), caster=ball)"
    ));
    let LightKind::Spot { position, target, .. } = light(&s, "sh").kind else {
        panic!()
    };
    let (pos, tgt) = (Vec3::from_array(position), Vec3::from_array(target));
    let c = evaluate_frame(&s.scene, 0.0).object_aabb["ball"].center();
    assert!((pos - tgt).normalized().cross((c - tgt).normalized()).length() < 1e-12);
    assert!((tgt - Vec3::new(1.0, 0.6, 0.0)).length() < 1e-12 && ((pos - tgt).length() - 5.0).abs() < 1e-9);
    let LightKind::Sun { direction, .. } = light(&s, "sun").kind else {
        panic!()
    };
    assert!((Vec3::from_array(direction) - (tgt - c).normalized()).length() < 1e-12);
    // Placed lights move with later turns (the camera moved, the highlight follows).
    let mut s = eval(&format!("{base}light_point(\"k\", highlight=ball)"));
    let p1 = pos_of(light(&s, "k"));
    s.eval_script("cam(\"hero\", pos=(6, 0, 1.5), target=(0, 0, 0.5))", false)
        .unwrap();
    assert!((pos_of(light(&s, "k")) - p1).length() > 1.0);
    // Redefining the id with a plain light replaces the placed one.
    s.eval_script("light_point(\"k\", pos=(1, 1, 3))", false).unwrap();
    assert_eq!(pos_of(light(&s, "k")), Vec3::new(1.0, 1.0, 3.0));
}

#[test]
fn placement_errors_leave_no_light() {
    let base =
        "floor = plane(10, 10)\nring = torus(0.5, 0.1) | ground()\ncam(\"top\", pos=(0, 0, 6), target=(0, 0, 0))\n";
    let err = |src: &str| {
        let mut s = SceneSession::new();
        s.eval_script(base, true).unwrap();
        let before = serde_json::to_string(&s.scene).unwrap();
        let e = s.eval_script(src, false).unwrap_err();
        assert_eq!(
            serde_json::to_string(&s.scene).unwrap(),
            before,
            "{src}: no half-made light"
        );
        e
    };
    let e = err("light_area(\"k\", highlight=ring)");
    assert!(
        e.starts_with("L1: light_area(\"k\"): the camera's ray toward the center of 'ring' misses it"),
        "{e}"
    );
    let e = err("light_area(\"k\", highlight=floor, pos=(1, 1, 1))");
    assert_eq!(e, "L1: light_area: pos= and highlight= both place the light; give one");
    let e = err("light_spot(\"k\", shadow=(1, 0, 0))");
    assert!(e.contains("shadow= needs caster="), "{e}");
    let e = err("light_spot(\"k\", direct=ring, caster=ring)");
    assert!(e.contains("caster= only applies with shadow="), "{e}");
    let e = err("light_area(\"k\", pos=(1, 1, 1), dist=2)");
    assert!(
        e.contains("dist= only applies when the light is placed by effect"),
        "{e}"
    );
    let e = err("light_area(\"k\", highlight=floor, direct=floor)");
    assert!(e.contains("give one of highlight=, direct=, shadow="), "{e}");
    let e = err("light_area(\"k\", highlight=floor, energy=5, irradiance=2)");
    assert!(e.contains("energy= or irradiance="), "{e}");
    let e = err("light_area(\"k\", highlight=teapot)");
    assert!(e.contains("no object 'teapot'"), "{e}");
    let e = err("light_area(\"k\", highlight=(8, 8, 0))");
    assert!(e.contains("the camera sees no surface toward"), "{e}");
    let e = err("light_spot(\"k\", shadow=(0.3, 0, 0), caster=ring, dist=0.1)");
    assert!(e.contains("inside or before the caster 'ring'"), "{e}");
    let e = err("light_area(\"k\", highlight=floor, cam=\"nope\")");
    assert!(e.contains("no camera 'nope' (cameras: top)"), "{e}");
}

#[test]
fn plain_lights_are_unchanged() {
    // The positional light calls build exactly the lights they always did (defaults included).
    let s = eval("light_area(\"k\")\nlight_area(\"m\", pos=(1, 2, 3), target=(0, 0, 1), size=(2, 1), energy=50)\nlight_sun()\nlight_point()\nlight_spot()");
    assert_eq!(ids(&s), ["k", "m", "sun_3", "point_4", "spot_5"]);
    let l = &s.scene.lights;
    assert_eq!(
        l[0].kind,
        LightKind::Area {
            position: [3.0, -3.0, 4.0],
            target: [0.0, 0.0, 0.5],
            size: [2.0, 2.0]
        }
    );
    assert_eq!((l[0].energy, l[0].color), (180.0, [1.0, 0.97, 0.92]));
    assert_eq!(
        l[1].kind,
        LightKind::Area {
            position: [1.0, 2.0, 3.0],
            target: [0.0, 0.0, 1.0],
            size: [2.0, 1.0]
        }
    );
    assert_eq!(
        l[2].kind,
        LightKind::Sun {
            direction: [-0.6, -0.5, -1.0],
            angle_deg: 1.5
        }
    );
    assert_eq!((l[2].energy, l[3].energy, l[4].energy), (3.5, 100.0, 240.0));
    assert_eq!(
        l[3].kind,
        LightKind::Point {
            position: [2.0, -2.0, 3.0],
            radius: 0.15
        }
    );
    assert_eq!(
        l[4].kind,
        LightKind::Spot {
            position: [3.0, -3.0, 4.0],
            target: [0.0, 0.0, 0.5],
            spot_deg: 45.0,
            blend: 0.2
        }
    );
}

#[test]
fn a_light_declared_again_under_its_id_replaces_it() {
    // Like objects and cameras: the later definition wins, placed where it stands; other lights keep their order.
    let s = eval("light_area(\"k\", energy=10)\nlight_point(\"p\")\nlight_spot(\"k\", pos=(1, 2, 3), energy=50)");
    assert_eq!(ids(&s), ["p", "k"]);
    assert!(matches!(
        light(&s, "k").kind,
        LightKind::Spot {
            position: [1.0, 2.0, 3.0],
            ..
        }
    ));
    assert_eq!(light(&s, "k").energy, 50.0);
    // Again in a later turn (an agent re-sending its light lines): still one light per id.
    let mut s = SceneSession::new();
    for energy in [10, 20, 30] {
        s.eval_script(
            &format!("light_area(\"key\", energy={energy})\nlight_area(\"fill\")"),
            false,
        )
        .unwrap();
    }
    assert_eq!(ids(&s), ["key", "fill"]);
    assert_eq!(light(&s, "key").energy, 30.0);
    // A rig role and a plain light share ids the same way, in either order.
    let s = eval(&format!(
        "light_area(\"rig_key\", energy=5)\nlight_rig(vase)\n{SET}cam(\"hero\", pos=(0, -6, 1.5), target=(0, 0, 0.4))"
    ));
    assert_eq!(ids(&s), ["rig_key", "rig_fill", "rig_rim"]);
    assert!(
        light(&s, "rig_key").energy > 5.0,
        "the rig's key replaced the plain light"
    );
    let s = eval(&format!(
        "light_rig(vase)\nlight_area(\"rig_key\", energy=5)\n{SET}cam(\"hero\", pos=(0, -6, 1.5), target=(0, 0, 0.4))"
    ));
    assert_eq!(ids(&s), ["rig_fill", "rig_rim", "rig_key"]);
    assert_eq!(light(&s, "rig_key").energy, 5.0);
}

#[test]
fn rig_and_expectations_in_one_script() {
    // Lights resolve before expectations are settled; a failure in either rolls the whole script back.
    let src = format!(
        "light_rig(vase)\nexpect(\"in_frame\", vase)\n{SET}cam(\"hero\", pos=(0, -6, 1.5), target=(0, 0, 0.4))"
    );
    let s = eval(&src);
    assert_eq!(ids(&s), ["rig_key", "rig_fill", "rig_rim"]);
    assert!(s.verify_expectations(None).unwrap().all_passed());
    let mut s = SceneSession::new();
    let e = s
        .eval_script(&format!("light_rig(vase)\nexpect(\"in_frame\", vase)\n{SET}"), true)
        .unwrap_err();
    assert!(e.contains("no camera"), "{e}");
    assert!(s.expectations().is_empty() && s.scene.lights.is_empty());
}

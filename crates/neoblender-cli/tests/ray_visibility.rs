//! `ray_visibility(id, ...)` (Cycles' Ray Visibility) on the CPU path tracer: each test looks at one thing that only
//! one ray type can change, so the effect is the whole picture (no pixel bookkeeping).
use neoblender_dsl::SceneSession;
use neoblender_render::{render_pathtrace, PathTraceOptions, RenderDevice};

/// Mean of the rendered picture (0..255 per channel), CPU, no denoiser.
fn mean(src: &str) -> [f64; 3] {
    let mut s = SceneSession::new();
    s.eval_script(src, true).unwrap();
    let frame = neoblender_kernel::evaluate_frame(&s.scene, 0.0);
    let opts = PathTraceOptions {
        width: 48,
        height: 36,
        samples: 48,
        denoise: false,
        seed: 7,
        device: RenderDevice::Cpu,
        ..PathTraceOptions::default()
    };
    let img = render_pathtrace(&s.scene, &frame, &opts);
    let n = (img.width * img.height) as f64;
    let mut m = [0.0; 3];
    for px in img.rgba.chunks(4) {
        for c in 0..3 {
            m[c] += px[c] as f64 / n;
        }
    }
    m
}

fn lum(m: [f64; 3]) -> f64 {
    0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]
}

/// A floor seen from straight above, lit only by an emitter above and out of view.
fn floor_scene(floor_mat: &str, extra: &str) -> String {
    format!(
        "units(\"m\")\nenv(\"solid\", strength=0)\n\
         floor = box(1, 1, 0.02) | move(0, 0, -0.01) | material({floor_mat})\n\
         lamp = box(3, 3, 0.02) | move(0, 0, 2.5) | material(\"emissive_warm\", emission_color=#ffffff, emission_strength=4)\n\
         cam(\"c\", pos=(0, 0, 1.2), target=(0, 0.0001, 0), lens=50)\n{extra}"
    )
}

#[test]
fn ray_visibility_parses_both_forms_and_copies_keep_it() {
    let src = "units(\"m\")\na = box(1, 1, 1)\nb = box(1, 1, 1) | move(2, 0, 0)\n\
         light_area(\"key\", pos=(0, -3, 3), target=(0, 0, 0), size=(1, 1), energy=50)\n\
         ray_visibility(\"a\", \"glossy shadow\")\nray_visibility(\"b\", diffuse=false)\nray_visibility(\"key\", glossy=false)\n";
    let mut s = SceneSession::new();
    s.eval_script(src, true).unwrap();
    let a = s.scene.visibility("a");
    assert!(
        a.glossy && a.shadow && !a.camera && !a.diffuse && !a.transmission,
        "{a:?}"
    );
    let b = s.scene.visibility("b");
    assert!(
        b.camera && !b.diffuse && b.glossy && b.transmission && b.shadow,
        "{b:?}"
    );
    assert!(!s.scene.visibility("key").glossy && s.scene.visibility("key").diffuse);
    // Switching everything back on removes the entry (the scene stays as before).
    s.eval_script(&format!("{src}ray_visibility(\"b\", diffuse=true)\n"), true)
        .unwrap();
    assert!(!s.scene.ray_visibility.contains_key("b"));
    let e = s
        .eval_script(&format!("{src}ray_visibility(\"a\", \"specular\")\n"), true)
        .unwrap_err();
    assert!(e.contains("camera, diffuse, glossy"), "{e}");
    let e = s
        .eval_script(&format!("{src}ray_visibility(\"nothing\", camera=false)\n"), true)
        .unwrap_err();
    assert!(e.contains("no object or light"), "{e}");
    // A line-up's copies keep their part's ray visibility.
    s.eval_script(
        "units(\"m\")\nbody = box(0.07, 0.008, 0.15)\nlens = cyl(0.006, 0.002) | move(0, -0.005, 0.12)\n\
         ray_visibility(\"lens\", shadow=false)\nshot(\"lineup\", subject=[\"body\", \"lens\"], copies=3)\n",
        true,
    )
    .unwrap();
    for k in 1..3 {
        let v = s.scene.visibility(&format!("lens__shot{k}"));
        assert!(!v.shadow && v.camera, "copy {k}: {v:?}");
        assert!(s.scene.visibility(&format!("body__shot{k}")).is_all());
    }
}

#[test]
fn a_lamp_hidden_from_diffuse_rays_lights_no_matte_floor() {
    // Paper with ior 1.0 has no specular layer: all it can take from the lamp is through its diffuse lobe.
    let paper = "\"paper\", ior=1.0";
    let lit = lum(mean(&floor_scene(paper, "")));
    let dark = lum(mean(&floor_scene(paper, "ray_visibility(\"lamp\", diffuse=false)\n")));
    assert!(lit > 40.0, "the lamp lights the floor: {lit}");
    assert!(
        dark < 0.03 * lit,
        "no direct or bounced diffuse light from the lamp: {dark} vs {lit}"
    );
}

#[test]
fn a_lamp_hidden_from_glossy_rays_leaves_no_reflection_in_a_mirror() {
    let mirror = lum(mean(&floor_scene("\"mirror\"", "")));
    let gone = lum(mean(&floor_scene(
        "\"mirror\"",
        "ray_visibility(\"lamp\", glossy=false)\n",
    )));
    let kept = lum(mean(&floor_scene(
        "\"mirror\"",
        "ray_visibility(\"lamp\", diffuse=false)\n",
    )));
    assert!(mirror > 40.0, "the mirror shows the lamp: {mirror}");
    assert!(
        gone < 0.03 * mirror,
        "glossy rays pass through the lamp: {gone} vs {mirror}"
    );
    assert!(
        (kept - mirror).abs() < 0.08 * mirror,
        "diffuse=false keeps the reflection: {kept} vs {mirror}"
    );
}

#[test]
fn shadow_and_camera_visibility_of_a_blocker() {
    // A plate between the lamp and the floor, filling the view.
    let plate = "plate = box(4, 4, 0.02) | move(0, 0, 0.6) | material(\"studio_clay\", base_color=#c02020)\n";
    let open = lum(mean(&floor_scene("\"studio_clay\"", "")));
    let unseen = mean(&floor_scene(
        "\"studio_clay\"",
        &format!("{plate}ray_visibility(\"plate\", camera=false)\n"),
    ));
    let no_shadow = lum(mean(&floor_scene(
        "\"studio_clay\"",
        &format!("{plate}ray_visibility(\"plate\", camera=false, shadow=false)\n"),
    )));
    // camera=false: the floor shows, not the red plate, and it lies in the plate's shadow.
    assert!(
        unseen[0] < unseen[1] * 1.6 + 2.0,
        "the red plate is not seen: {unseen:?}"
    );
    assert!(
        lum(unseen) < 0.4 * open,
        "the hidden plate still casts its shadow: {} vs {open}",
        lum(unseen)
    );
    // shadow=false as well: shadow rays pass, so the lamp's light-sampled part reaches the floor again (rays sampled
    // from the floor's BSDF still meet the plate, as in Cycles, so not all of it).
    assert!(
        no_shadow > 2.0 * lum(unseen) && no_shadow > 0.5 * open,
        "shadow rays pass through: {no_shadow} vs {open}"
    );
}

#[test]
fn an_area_light_hidden_from_glossy_rays_lights_but_leaves_no_highlight() {
    let light = "light_area(\"key\", pos=(0, 0, 2.5), target=(0, 0, 0), size=(3, 3), energy=200)\n";
    let scene = |mat: &str, vis: &str| {
        format!(
            "units(\"m\")\nenv(\"solid\", strength=0)\n\
             floor = box(1, 1, 0.02) | move(0, 0, -0.01) | material({mat})\n\
             cam(\"c\", pos=(0, 0, 1.2), target=(0, 0.0001, 0), lens=50)\n{light}{vis}"
        )
    };
    let matte = lum(mean(&scene("\"studio_clay\"", "")));
    let matte_hidden = lum(mean(&scene(
        "\"studio_clay\"",
        "ray_visibility(\"key\", glossy=false)\n",
    )));
    let mirror = lum(mean(&scene("\"mirror\"", "")));
    let mirror_hidden = lum(mean(&scene("\"mirror\"", "ray_visibility(\"key\", glossy=false)\n")));
    assert!(matte > 40.0 && mirror > 40.0, "{matte} {mirror}");
    assert!(
        (matte_hidden - matte).abs() < 0.12 * matte,
        "still lights the matte floor: {matte_hidden} vs {matte}"
    );
    assert!(
        mirror_hidden < 0.03 * mirror,
        "no reflection of it: {mirror_hidden} vs {mirror}"
    );
}

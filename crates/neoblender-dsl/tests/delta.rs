//! Incremental edits have more identity than a serialized object summary.
use neoblender_dsl::SceneSession;
use neoblender_ir::{Constraint, SceneDiff, SceneSummary};
use serde_json::{json, to_value};

fn quiet(diff: &SceneDiff, unchanged: usize) {
    // Preserve the previous compact JSON shape for unchanged scenes.
    let old = json!({"added":[], "removed":[], "modified":[], "unchanged_count":unchanged, "anim_changed":false});
    assert_eq!(to_value(diff).unwrap(), old);
    assert_eq!(
        to_value(serde_json::from_value::<SceneDiff>(old.clone()).unwrap()).unwrap(),
        old
    );
}

#[test]
fn identical_names_do_not_hide_material_or_texture_edits() {
    let mut s = SceneSession::new();
    s.scene.images.insert("ink", 1, 2, vec![99; 8]).unwrap();
    let src = r#"
        a = cube(1) | mat("paint", roughness=.3, base_color_map="ink", project="flat")
        b = cube(1) | mat("paint", roughness=.3, base_color_map="ink", project="flat")
        c = cube(1) | mat("gold")
    "#;
    let (before, _) = s.eval_script(src, true).unwrap();
    let edited = src.replace(".3", ".6");
    let (after, d) = s.eval_script(&edited, true).unwrap();
    assert_eq!(before.objects, after.objects);
    assert_eq!(d.modified, ["a", "b"]);
    assert_eq!(d.unchanged_count, 1);
    quiet(&s.eval_script(&edited, true).unwrap().1, 3);

    s.snapshot("original");
    s.scene.images.insert("ink", 2, 1, vec![99; 8]).unwrap();
    // An empty incremental edit must also see host-side image changes.
    assert_eq!(s.eval_script("", false).unwrap().1.modified, ["a", "b"]);
    s.scene.images.insert("ink", 2, 1, vec![99; 8]).unwrap();
    s.scene.images.insert("spare", 1, 1, vec![0; 4]).unwrap();
    quiet(&s.observe_delta().1, 3);
    s.scene.images.insert("ink", 2, 1, vec![87; 8]).unwrap();
    let err = s
        .eval_script_checked("a=cube(9)", false, |_| Err("rejected".into()))
        .unwrap_err();
    assert_eq!(err, "rejected");
    assert_eq!(s.observe_delta().1.modified, ["a", "b"]);
    s.rollback("original").unwrap();
    assert_eq!(s.eval_script("", false).unwrap().1.modified, ["a", "b"]);
    quiet(&s.observe_delta().1, 3);
}

#[test]
fn moving_only_the_procedural_texture_marks_all_instances_modified() {
    use neoblender_ir::{Mat4, Vec3};

    let mut s = SceneSession::new();
    let (before, _) = s
        .eval_script(
            r#"a=cube(1) | mat("checker")
               b=cube(1) | mat("checker") | move(2,0,0)"#,
            true,
        )
        .unwrap();
    let id = s.scene.objects["a"].mesh_id.clone();
    assert_eq!(id, s.scene.objects["b"].mesh_id);
    quiet(&s.observe_delta().1, 2);
    for x in [0.25, 0.5] {
        let transform = Mat4::from_translation(Vec3::new(x, 0., 0.));
        s.scene.meshes.get_mut(&id).unwrap().texture_spaces = vec![Some(transform)];
        let (summary, d) = s.observe_delta();
        assert_eq!(before.objects, summary.objects);
        assert_eq!(d.modified, ["a", "b"]);
        quiet(&s.observe_delta().1, 2);
    }
}

#[test]
fn topology_reuse_validates_vertices_and_indices_and_refreshes_all_attributes() {
    let mut s = SceneSession::new();
    s.eval_script("a=sphere(1,48,24)\nb=sphere(1,48,24) | move(1,0,0)", true)
        .unwrap();
    let id = s.scene.objects["a"].mesh_id.clone();
    assert_eq!(id, s.scene.objects["b"].mesh_id);
    quiet(&s.observe_delta().1, 2);
    macro_rules! edit {
        ($m:ident, $edit:expr) => {{
            let $m = s.scene.meshes.get_mut(&id).unwrap();
            $edit;
            let (summary, d) = s.observe_delta();
            assert_eq!(d.modified, ["a", "b"], "{}", stringify!($edit));
            assert_eq!(
                to_value(&summary).unwrap(),
                to_value(SceneSummary::from_scene(&s.scene)).unwrap()
            );
            quiet(&s.observe_delta().1, 2);
            summary
        }};
    }
    let initial = s.observe_delta().0.objects["a"].hash;
    let tiny = edit!(m, m.positions[1][2] += 1e-10);
    assert_eq!(tiny.objects["a"].hash, initial);
    edit!(m, m.uvs = vec![[0.25, 0.25]; m.positions.len()]);
    edit!(m, m.extra_uvs = m.uvs.clone());
    edit!(m, m.normals = vec![[0., 0., 1.]; m.positions.len()]);
    edit!(m, m.source_normals = true);
    edit!(m, m.smooth_angle_deg += 1.);
    edit!(m, m.skin_joints = vec![[1, 0, 0, 0]; m.positions.len()]);
    edit!(m, m.skin_weights = vec![[1., 0., 0., 0.]; m.positions.len()]);
    let opened = edit!(m, m.indices[0] = m.indices[1]);
    assert!(!opened.objects["a"].wt);
    edit!(m, m.positions[1][2] = 10.);
}

#[test]
fn ordered_deltas_and_hidden_parents_even_when_bounds_are_symmetric() {
    let mut s = SceneSession::new();
    let (first, _) = s
        .eval_script(
            "root=cube(1)\nhide(root)\na=cube(1)\nc=cube(1) | parent(\"root\")\ne=cube(1)\ng=cube(1)",
            true,
        )
        .unwrap();
    s.scene.objects.get_mut("root").unwrap().transform.scale[0] = -1.;
    let (second, d) = s.observe_delta();
    assert_eq!(first.objects, second.objects);
    assert_eq!(d.modified, ["c"]);
    s.scene.ray_visibility.entry("c".into()).or_default().camera = false;
    assert_eq!(s.observe_delta().1.modified, ["c"]);
    let (third, d) = s
        .eval_script(
            "root=cube(1)\nhide(root)\nb=cube(1)\nc=cube(1) | parent(\"root\")\nd=cube(1)\ng=cube(1)\nh=cube(1)",
            true,
        )
        .unwrap();
    assert_eq!(d.added, ["b", "d", "h"]);
    assert_eq!(d.removed, ["a", "e"]);
    assert_eq!(d.modified, ["c"]);
    assert_eq!(d.unchanged_count, 1);
    let compact = SceneDiff::compute(&second, &third);
    assert_eq!(compact.removed, d.removed);
    assert_eq!(compact.added, d.added);
    s.scene.objects.get_mut("root").unwrap().transform.translation[1] = 0.25;
    assert_eq!(SceneDiff::compute(&third, &s.observe_delta().0).modified, ["c"]);
    quiet(&s.observe_delta().1, 5);
}

#[test]
fn equal_track_counts_and_scene_wide_edits() {
    let mut s = SceneSession::new();
    let src = r#"
        timeline(fps=30,frames=24)
        a=cube(1)
        turntable(a,0..24,deg=60)
        cam("hero",pos=(2,-3,1),target=(0,0,0),lens=40)
        light_area("key",pos=(2,-2,3),target=(0,0,0),size=(1,1),energy=10)
    "#;
    let (first, _) = s.eval_script(src, true).unwrap();
    let (second, d) = s.eval_script(&src.replace("deg=60", "deg=120"), true).unwrap();
    assert_eq!(first.anim_tracks, second.anim_tracks);
    assert!(d.anim_changed);
    assert!(d.to_compact_text(&second).contains("animation changed"));
    let (third, d) = s.eval_script("timeline(fps=25,frames=24)", false).unwrap();
    assert!(d.anim_changed && SceneDiff::compute(&second, &third).anim_changed);
    s.scene.constraints.push(Constraint::LimitLocation {
        object_id: "a".into(),
        min: [0.; 3],
        max: [1.; 3],
    });
    assert!(s.observe_delta().1.anim_changed);
    s.scene.ray_visibility.entry("key".into()).or_default().shadow = false;
    assert!(s.observe_delta().1.lights_changed);
    s.scene.cameras[0].lens_mm += 1.;
    s.scene.lights[0].energy += 10.;
    s.scene.render_settings.clamp_indirect = Some(2.);
    let (summary, d) = s.eval_script("env(\"dark_studio\",strength=.4)", false).unwrap();
    assert!(d.environment_changed && d.camera_changed && d.lights_changed && d.settings_changed);
    assert!(!d.anim_changed);
    assert_eq!(d.unchanged_count, 1);
    for label in ["lights", "environment", "camera", "settings"] {
        assert!(d.to_compact_text(&summary).contains(&format!("{label} changed")));
    }
    quiet(&s.observe_delta().1, 1);
}

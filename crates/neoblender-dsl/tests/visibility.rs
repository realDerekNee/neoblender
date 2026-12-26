use neoblender_dsl::SceneSession;
use neoblender_kernel::evaluate_frame;

fn stage(code: &str) -> SceneSession {
    let mut s = SceneSession::new();
    s.eval_script(
        &format!("{code}\ncam(\"main\",pos=(0,-8,1),target=(0,0,1),lens=40)"),
        true,
    )
    .unwrap();
    s
}

#[test]
fn a_blocked_rack_has_a_verified_runnable_camera() {
    let mut s = stage(
        r#"
rack=box(1.2,.2,1.2)|move(0,1,1)|tag("must_see:display")
pier=box(1,.4,2.4)|move(0,-2,1.2)
"#,
    );
    let lint = s.lint(false, 1.);
    assert!(lint.feedback_text().contains("blocked by pier"));
    let report = lint.composition.unwrap();
    let rack = &report.subjects[0];
    assert_eq!(rack.label, "display");
    assert_eq!(rack.visible_pixels, 0);
    assert!(rack.projected_pixels > 100);
    assert!(!rack.clipped);
    assert_eq!(rack.blockers[0].fraction, 1.);
    let next = report.camera.unwrap();
    assert!(next.predicted[0].visible_fraction > 0.9);
    s.eval_script(&next.command, false).unwrap();
    let replay = s.lint(false, 1.).composition.unwrap();
    assert_eq!(replay.subjects[0].visible_pixels, next.predicted[0].visible_pixels);
}

#[test]
fn silhouette_union_counts_overlap_once_and_only_the_front_blocker() {
    let s = stage(
        r#"
left=box(1,.1,1)|move(-.5,0,1)|tag("must_see:pair")
right=box(1,.1,1)|move(.5,0,1)|tag("must_see:pair")
near=box(.8,.1,1.4)|move(.4,-2,1)
far=box(.7,.1,1.2)|move(.4,-1,1)
"#,
    );
    let r = s.lint(false, 1.).composition.unwrap();
    assert_eq!(r.subjects.len(), 1);
    let a = &r.subjects[0];
    assert!((0.45..0.56).contains(&a.visible_fraction));
    assert_eq!(a.blockers.len(), 1);
    assert_eq!(a.blockers[0].id, "near");
    assert_eq!(a.blockers[0].pixels + a.visible_pixels, a.projected_pixels);
}

#[test]
fn crop_hidden_and_behind_are_distinct_even_when_no_pixels_survive() {
    let mut s = stage(
        r#"
a=cube(1)|move(3.55,0,1)|tag("must_see")
b=cube(1)|move(0,-9,1)|tag("must_see")
c=cube(1)|tag("must_see")
"#,
    );
    s.scene.objects.get_mut("c").unwrap().visible = false;
    let r = s.lint(false, 1.).composition.unwrap();
    let a = &r.subjects[0];
    assert!(a.clipped && !a.behind_camera && a.visible_pixels > 0);
    assert_eq!(a.visible_fraction, 1.);
    assert!(r.subjects[1].behind_camera);
    assert_eq!(r.subjects[1].visible_pixels, 0);
    assert!(!r.subjects[2].clipped);
    assert_eq!(r.subjects[2].projected_pixels, 0);
}

#[test]
fn flag_geometry_against_air_and_distinguish_dangling_materials_from_clay() {
    let mut s = stage(
        r#"
deck=floor(4,4)|mat(#fdfdfd)
pot=cube(.1)
spout=cube(.1)|move(1,0,0)
handle=cube(.1)|move(-1,0,0)|tag("clay_ok")
"#,
    );
    s.scene.objects.get_mut("spout").unwrap().material_id = "missing".into();
    let r = s.lint(false, 1.).composition.unwrap();
    assert_eq!(r.edges[0].id, "deck");
    assert_eq!(r.default_clay, ["pot"]);
    assert_eq!(r.missing_material, ["spout"]);
    s.scene.objects.get_mut("deck").unwrap().tags.push("edge_ok".into());
    assert!(s.lint(false, 1.).composition.unwrap().edges.is_empty());
}

#[test]
fn measured_pose_and_aspect_control_the_mask() {
    let s = stage(
        r#"
gate=box(1,.2,2)|move(0,-2,1)
lamp=cube(.4)|move(0,0,1)|tag("must_see")
anim(gate,0..24,move=(3,-2,1))
"#,
    );
    let snapshot = |t| s.lint_at(&evaluate_frame(&s.scene, t), false, 0.5).composition.unwrap();
    assert_eq!(snapshot(0.).subjects[0].visible_pixels, 0);
    assert_eq!(snapshot(24.).subjects[0].visible_fraction, 1.);
    assert_eq!(snapshot(24.).sample_size, [192, 384]);
}

#[test]
fn highly_transmissive_glazing_does_not_count_as_an_opaque_wall() {
    let s = stage(
        r#"
glass=box(4,.1,2)|move(0,-2,1)|mat("glass",transmission=1)
sign=cube(.6)|move(0,0,1)|tag("must_see")
"#,
    );
    let r = s.lint(false, 1.).composition.unwrap();
    assert_eq!(r.subjects[0].visible_fraction, 1.);
    assert!(!r.notes.is_empty());
}

#[test]
fn main_motion_cannot_be_fixed_by_appending_a_still() {
    let mut s = stage(
        r#"
rack=cube(1)|move(0,1,1)|tag("must_see")
pier=box(1,.4,2.4)|move(0,-2,1.2)
"#,
    );
    s.eval_script(
        r#"dolly_cam("main",0..24,from=(0,-8,1),to=(0,-8,1),target=(0,0,1))"#,
        false,
    )
    .unwrap();
    let report = s.lint(false, 1.).composition.unwrap();
    assert_eq!(report.subjects[0].visible_pixels, 0);
    assert!(report.camera.is_none());
    assert!(report.notes.iter().any(|n| n.contains("track")));
}

#[test]
fn instance_override_typos_are_reported_without_defining_a_fake_preset() {
    let s = stage(
        r#"
_post=cube(1)
inst(_post,at=[(0,0,0)],mat="brasss",names=["post"])
"#,
    );
    assert!(s
        .warnings()
        .iter()
        .any(|w| w.contains("brasss") && w.contains("studio_clay")));
    assert!(!s.scene.materials.contains_key("brasss"));
    assert_eq!(s.lint(false, 1.).composition.unwrap().default_clay, ["post"]);
}

#[test]
fn an_untagged_vertical_backdrop_can_end_inside_the_picture() {
    let s = stage("backdrop=box(5,.1,3)|move(0,1,1.5)|mat(#fff)");
    let r = s.lint(false, 1.).composition.unwrap();
    assert_eq!(r.edges[0].id, "backdrop");
    assert_eq!(r.camera_id, "main");
}

#[test]
fn decorative_background_props_are_not_mistaken_for_set_boundaries() {
    let s = stage(
        r#"
pine=sphere(.9)|move(-2,1,1.3)|mat(#685)|tag("backdrop")
wall=box(3,.1,3)|move(1,1,1.5)|mat(#fff)|tag("backdrop")
"#,
    );
    let r = s.lint(false, 1.).composition.unwrap();
    assert_eq!(r.edges.len(), 1);
    assert_eq!(r.edges[0].id, "wall");
}

#[test]
fn diagonal_strips_near_the_eye_do_not_exhaust_the_entire_mask_budget() {
    // Diagonal slats with nearly full-frame bounding boxes. Their narrow
    // silhouettes leave a clear view of the target in the opposite corner.
    let mut script = String::from("target=cube(.4)|move(-1.7,0,2.6)|tag(\"must_see\")\n");
    for i in 0..120 {
        let z = 0.97 - i as f64 * 0.0008;
        script.push_str(&format!(
            "slat{i}=box(2,.001,.0004)|rot(0,-45,0)|move(0,-7,{z})|mat(#a37)\n"
        ));
    }
    let s = stage(&script);
    let r = neoblender_kernel::review_composition(&s.scene, &evaluate_frame(&s.scene, 0.), 1.).unwrap();
    assert_eq!(r.subjects[0].visible_fraction, 1.);
}

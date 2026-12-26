//! Site primitives are ordinary grouped solids, including in persistent edits.
use neoblender_dsl::SceneSession;
use neoblender_ir::{SceneSummary, Vec3};
use neoblender_kernel::{evaluate_frame, measure_ray};

fn scene(code: &str) -> (SceneSession, SceneSummary) {
    let mut s = SceneSession::new();
    let (summary, _) = s.eval_script(code, true).unwrap();
    (s, summary)
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-8, "{a} != {b}");
}

fn size(summary: &SceneSummary, expected: [f64; 3]) {
    let extent = Vec3::from_array(summary.bounds_max) - Vec3::from_array(summary.bounds_min);
    for (actual, want) in extent.to_array().into_iter().zip(expected) {
        close(actual, want);
    }
}

#[test]
fn named_parts_are_closed_and_have_materials_and_framing_tags() {
    let (s, summary) = scene(
        r#"
        elm = tree(6, w=4, seed=4, detail=2, color=#66864a, bark=#684a37) | move(-4,3,0)
        hedge = shrub(0.9,w=1.6,seed=2)
        hills = ridge(120,14,depth=18,layers=3,seed=9) | move(0,40,0)
        court = paving(9,5,tile=(.8,.4),gap=.012)
        edge = curb(8,w=.16,h=.14)
        walk = path([(-1,-8),(-1,-5),(2,-3),(2,0)],w=1.4,curb=.10)
        lane = road([(-10,-6),(10,-6)],w=5.6)
        "#,
    );
    assert!(summary.total_tris < 100_000);
    for (id, obj) in &s.scene.objects {
        let mesh = &s.scene.meshes[&obj.mesh_id];
        let stats = mesh.topology_stats();
        assert!(stats.watertight && stats.degenerate_tris == 0, "{id}: {stats:?}");
        assert!(mesh.signed_volume() > 0., "{id}");
        assert!(s.scene.materials.contains_key(&obj.material_id));
        assert!(mesh.positions.iter().flatten().all(|p| p.is_finite()));
        let owner = obj.parent.as_deref().unwrap_or(id);
        if owner != id {
            assert!(obj.tags.contains(&format!("part_of:{owner}")));
        }
        let expected = if matches!(owner, "elm" | "hedge" | "hills") {
            "backdrop"
        } else {
            "floor"
        };
        assert!(obj.tags.iter().any(|tag| tag == expected), "{id}");
    }
}

#[test]
fn seeded_canopies_fit_the_requested_dimensions_and_scale_with_detail() {
    let mut tris = 0;
    for detail in 0..=2 {
        let (s, summary) = scene(&format!("elm=tree(h=5,w=4,seed=0,detail={detail})"));
        size(&summary, [4., 4., 5.]);
        close(summary.bounds_min[2], 0.);
        assert!(summary.total_tris > tris && summary.total_tris < 40_000);
        tris = summary.total_tris;
        assert_eq!(s.scene.objects.len(), 4);
        assert!(s.scene.objects.contains_key("elm_leaves"));
    }
    let (s, summary) = scene("a=shrub(seed=10)\nb=shrub(seed=11)\nc=shrub(seed=10)\nd=shrub(seed=10,fade=.6)");
    size(&scene("b=shrub(seed=11)").1, [1.35, 1.35, 0.9]);
    assert_eq!(summary.objects["a_leaves"].hash, summary.objects["c_leaves"].hash);
    assert_ne!(summary.objects["a_leaves"].hash, summary.objects["b_leaves"].hash);
    let rgb = |id: &str| s.scene.materials[&s.scene.objects[id].material_id].base_color;
    assert_eq!(rgb("a_leaves"), rgb("c_leaves"));
    assert!(rgb("a_leaves")[2] < rgb("d_leaves")[2]);
    assert_eq!(summary.objects["a_leaves"].mat, summary.objects["c_leaves"].mat);
}

#[test]
fn distant_layers_recede_along_y_and_use_scene_units() {
    let (s, summary) = scene(
        r#"units("cm")
        hills=ridge(8000,1200,depth=2000,layers=3,seed=5)"#,
    );
    size(&summary, [8000., 2000., 1200.]);
    let mut previous = None;
    for id in ["hills", "hills_range_2", "hills_range_3"] {
        let obj = &summary.objects[id];
        let blue = s.scene.materials[&obj.mat].base_color[2];
        if let Some((y, z, b)) = previous {
            assert!(obj.pos[1] > y && obj.size[2] > z && blue > b);
        }
        previous = Some((obj.pos[1], obj.size[2], blue));
    }
    let (_, cm) = scene("units(\"cm\")\nk=curb(800)");
    size(&cm, [800., 16., 14.]);
    let (_, mm) = scene("units(\"mm\")\nk=paving(4000,2000)");
    size(&mm, [4000., 2000., 70.]);
}

#[test]
fn offset_curbs_meet_at_the_bend_and_the_deck_spans_the_joints() {
    let (s, summary) = scene("walk=path([(0,0),(5,0),(5,0),(5,4)],w=1.4,h=.07,curb=.1)");
    size(&summary, [5.8, 4.8, 0.092]);
    let frame = evaluate_frame(&s.scene, 0.);
    let z = |x, y| {
        let hit = measure_ray(&s.scene, &frame, [x, y, 1.], [0., 0., -1.])
            .unwrap()
            .hit
            .unwrap();
        1. - hit.distance
    };
    close(z(2.46, 0.03), 0.07);
    close(z(5.01, 2.26), 0.07);
    close(z(2.56, 0.75), 0.092);
    // The miter joint between courses exposes the recessed bed.
    close(z(5.001, 0.), 0.056);
    let (_, road) = scene("r=road([(-10,-6),(10,-6)])");
    size(&road, [20., 5.92, 0.175]);
    let (_, plain) = scene("r=road([(-10,-6),(10,-6)],curb=0)");
    size(&plain, [20., 5.6, 0.07]);
    assert_eq!(plain.object_count, 1);
}

#[test]
fn placement_replacement_and_instancing_keep_ownership() {
    let (mut s, _) = scene(
        r#"
        patio=paving(5,3,h=.12)
        oak_leaves=cube(.2)
        oak=tree(detail=0) | on(patio) | collection("Garden")
        _bush=shrub(detail=0)
        inst(_bush,at=[(4,0,0),(6,0,0)],names=["a","b"])
        "#,
    );
    let objects = &s.scene.objects;
    close(objects["oak"].transform.translation[2], 0.12);
    assert_eq!(objects["oak_leaves_2"].collection, "Garden");
    assert_eq!(objects["a_tips"].mesh_id, objects["b_tips"].mesh_id);
    assert!(!objects.contains_key("_bush"));
    s.eval_script("oak=cube(1)\ndelete(a)\ndelete(patio)", false).unwrap();
    let objects = &s.scene.objects;
    assert!(objects.contains_key("oak_leaves"));
    assert!(objects.contains_key("b_tips"));
    assert!(!objects.contains_key("oak_leaves_2") && !objects.contains_key("a_tips"));
    assert!(!objects.keys().any(|id| id.starts_with("patio")));
    assert!(objects.values().all(|o| s.scene.meshes.contains_key(&o.mesh_id)));
}

#[test]
fn invalid_or_unbounded_requests_leave_the_previous_scene_alone() {
    let (mut s, before) = scene("keep=cube(1)");
    for (call, expected) in [
        ("tree(-1)", "positive"),
        ("shrub(seed=-3)", "seed"),
        ("tree(seed=1.2)", "seed"),
        ("tree(detail=3)", "detail"),
        ("ridge(layers=7)", "layers"),
        ("tunnel(3,3,4,span=5)", "span"),
        ("tunnel(3,3,4,rise=3)", "rise"),
        ("masonry(6,4,opening=(-2,0,3,2))", "jamb"),
        ("masonry(6,4,opening=(0,1,2,3))", "lintel"),
        ("masonry(6,4,opening=(2,3))", "opening"),
        ("masonry(60,40,tile=(.02,.02))", "4096"),
        ("grove(layers=0)", "layers"),
        ("grove(count=32,layers=4)", "96"),
        ("grove(kind=\"giant\")", "kind"),
        ("ridge(fade=2)", "fade"),
        ("tree(colour=#fff)", "colour"),
        ("paving(8,4,curb=2)", "curb"),
        ("paving(tile=(0,.5))", "tile"),
        ("paving(40,50,tile=.001)", "4096"),
        ("paving(3,5,gap=.9)", "gap"),
        ("curb(50000,step=.01)", "4096"),
        ("path([(0,0),(0,0)])", "distinct"),
        ("path([(0,0),1])", "pair"),
        ("path([(0,0),(1,0),(0,0)])", "reverses"),
        ("path([(0,0),(1,0),(1,1)],w=4)", "too wide"),
        ("road([(0,0),(10,10),(0,10),(10,0)],w=1)", "overlap"),
    ] {
        let err = s.eval_script(&format!("keep={call}"), false).unwrap_err();
        assert!(err.contains(expected), "{call}: {err}");
        let (summary, _) = s.observe_delta();
        assert_eq!(summary.object_count, 1);
        assert_eq!(summary.objects["keep"].hash, before.objects["keep"].hash);
    }
}

fn closed_parts(s: &SceneSession, backdrop: bool) {
    for (id, obj) in &s.scene.objects {
        let mesh = &s.scene.meshes[&obj.mesh_id];
        let stats = mesh.topology_stats();
        assert!(stats.watertight && stats.degenerate_tris == 0, "{id}: {stats:?}");
        assert!(mesh.signed_volume() > 0., "{id}");
        assert!(s.scene.materials.contains_key(&obj.material_id));
        assert!(!obj.tags.iter().any(|tag| tag == "floor"));
        assert_eq!(obj.tags.iter().any(|tag| tag == "backdrop"), backdrop);
    }
}

#[test]
fn tunnel_has_a_clear_bore_and_an_embankment_on_both_sides() {
    for detail in 0..=2 {
        let (s, summary) = scene(&format!(
            "hill=tunnel(4,5,9,span=16,rise=9,detail={detail},seed=27,stone=#cfbc99)"
        ));
        size(&summary, [16., 9., 9.]);
        close(summary.bounds_min[2], 0.);
        closed_parts(&s, false);
        let frame = evaluate_frame(&s.scene, 0.);
        let hit = |x, z| measure_ray(&s.scene, &frame, [x, -12., z], [0., 1., 0.]).unwrap().hit;
        assert!(hit(0.01, 4.98).is_none());
        assert!(hit(-1.97, 2.5).is_none());
        assert!(hit(1.97, 0.1).is_none());
        assert!(hit(1.97, 4.6).is_some());
        assert!(hit(-5., 1.).is_some() && hit(5., 1.).is_some());
        assert!(hit(0., 7.).is_some());
        assert!(summary.total_tris < 40_000);
    }
}

#[test]
fn masonry_preserves_doorways_window_sills_and_recessed_joints() {
    for sill in [0., 0.75] {
        let (s, summary) = scene(&format!(
            "wall=masonry(6,3,.4,tile=(.5,.25),opening=(-1,{sill},2,2),gap=.01)"
        ));
        size(&summary, [6., 0.4, 3.]);
        closed_parts(&s, false);
        let frame = evaluate_frame(&s.scene, 0.);
        let hit = |x, z| measure_ray(&s.scene, &frame, [x, -2., z], [0., 1., 0.]).unwrap().hit;
        assert!(hit(-1.2, 1.).is_none());
        assert_eq!(hit(-1.2, 0.3).is_some(), sill > 0.);
        assert!(hit(-1.2, 2.9).is_some());
        assert!(hit(-2.1, 1.2).is_some() && hit(0.2, 1.2).is_some());
        close(hit(0.25, sill + 0.125).unwrap().distance, 1.8);
        assert!(hit(0.5, sill + 0.125).unwrap().distance > 1.8);
    }
    let (_, plain) = scene("wall=masonry(6,3,.4,detail=0)");
    size(&plain, [6., 0.4, 3.]);
    assert_eq!(plain.object_count, 1);
}

#[test]
fn grove_has_seeded_grounded_stems_and_atmospheric_layers() {
    let (s, summary) = scene(
        r#"
        units("cm")
        hill=grove(1800,650,depth=500,layers=3,count=5,kind="bamboo",seed=47)
    "#,
    );
    size(&summary, [1800., 500., 650.]);
    close(summary.bounds_min[2], 0.);
    closed_parts(&s, true);
    let mut last = None;
    for id in ["hill", "hill_stems_2", "hill_stems_3"] {
        let obj = &s.scene.objects[id];
        let blue = s.scene.materials[&obj.material_id].base_color[2];
        let bb = evaluate_frame(&s.scene, 0.).object_aabb[id];
        close(bb.min.z, 0.);
        if let Some((y, b)) = last {
            assert!(bb.center().y > y && blue > b);
        }
        last = Some((bb.center().y, blue));
    }
    let (_, samples) = scene("a=grove(seed=2,count=3)\nb=grove(seed=2,count=3)\nc=grove(seed=3,count=3)");
    assert_eq!(samples.objects["a"].hash, samples.objects["b"].hash);
    assert_ne!(samples.objects["a"].hash, samples.objects["c"].hash);
    assert!(samples.total_tris < 100_000);
}

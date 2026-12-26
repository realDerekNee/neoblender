use super::{arr, idx, verify, Doc};
use crate::glb::{export_glb_bytes, export_glb_with_aspect};
use neoblender_ir::{
    AnimChannel, AnimTrack, Camera, Easing, Keyframe, Scene, SceneObject, Timeline, Transform, TriMesh,
};
use serde_json::json;

fn scene() -> Scene {
    let mut scene = Scene {
        timeline: Timeline {
            start_frame: 10,
            end_frame: 14,
            fps: 2.,
        },
        cameras: vec![Camera::default()],
        ..Scene::default()
    };
    // A mesh ensures the camera index and its node index differ.
    scene.meshes.insert(
        "tri".into(),
        TriMesh::new(vec![[0.; 3], [1., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]]),
    );
    scene.objects.insert(
        "tri".into(),
        SceneObject {
            id: "tri".into(),
            mesh_id: "tri".into(),
            material_id: "studio_clay".into(),
            transform: Transform::default(),
            parent: None,
            rig_attach: None,
            visible: true,
            collection: "Scene".into(),
            tags: vec![],
        },
    );
    scene
}

fn track(id: &str, channel: AnimChannel, keys: &[(f64, f64, Easing)]) -> AnimTrack {
    AnimTrack {
        target_id: id.into(),
        channel,
        keyframes: keys
            .iter()
            .map(|&(frame, value, easing)| Keyframe {
                frame,
                value: [value; 3],
                easing,
            })
            .collect(),
    }
}

fn samples(doc: &Doc<'_>, i: usize) -> (Vec<f64>, Vec<f64>) {
    let clip = &doc.json["animations"][0];
    let sampler = &clip["samplers"][idx(&clip["channels"][i], "sampler").unwrap()];
    let data = |field| doc.accessor(idx(sampler, field).unwrap()).unwrap().0;
    (data("input"), data("output"))
}

fn fov(lens: f64, aspect: f64) -> f64 {
    f64::from((2. * (18. / (lens * aspect)).atan()) as f32)
}

#[test]
fn portrait_zoom_and_cut_target_separate_cameras_on_the_clip_clock() {
    let mut scene = scene();
    for id in ["zoom", "cut"] {
        scene.cameras.push(Camera {
            id: id.into(),
            ..Camera::default()
        });
    }
    scene.animations = vec![
        track(
            "zoom",
            AnimChannel::CameraLens,
            &[(8., 20., Easing::Linear), (16., 100., Easing::Linear)],
        ),
        track(
            "cut",
            AnimChannel::CameraLens,
            &[(9., 35., Easing::Step), (12.5, 80., Easing::Linear)],
        ),
    ];
    let aspect = 9. / 16.;
    let path = std::env::temp_dir().join(format!("nb-camera-portrait-{}.glb", std::process::id()));
    export_glb_with_aspect(&scene, &path, aspect).unwrap();
    assert!(export_glb_with_aspect(&scene, &path, 0.).is_err());
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let doc = Doc::parse(&bytes, None).unwrap();
    let report = verify(&doc, &scene);
    assert!(report.issues.is_empty(), "{report:?}");
    assert_eq!(
        (report.expected_channels, report.file_channels, report.checked_keys),
        (2, 2, 11)
    );
    assert_eq!(report.end_seconds, 2.);
    let gltf = &doc.json;
    assert!(gltf.get("extensionsRequired").is_none());
    assert!(arr(gltf, "extensionsUsed").contains(&json!("KHR_animation_pointer")));
    assert_eq!(gltf["nodes"][2]["camera"], 1);
    let clip = &gltf["animations"][0];
    for i in 0..2 {
        let target = &clip["channels"][i]["target"];
        assert_eq!(target["path"], "pointer");
        assert!(target.get("node").is_none());
        let pointer = format!("/cameras/{}/perspective/yfov", i + 1);
        assert_eq!(target["extensions"]["KHR_animation_pointer"]["pointer"], pointer);
        let first = gltf.pointer(&pointer).unwrap().as_f64().unwrap();
        assert_eq!(gltf["cameras"][i + 1]["perspective"]["aspectRatio"], aspect);
        assert_eq!(first as f32, samples(&doc, i).1[0] as f32);
    }
    // Even with linear focal length keys, interpolation in yfov alone
    // would miss the 60 mm midpoint. Both cuts are inside the original leg.
    assert_eq!(clip["samplers"][0]["interpolation"], "LINEAR");
    let (times, values) = samples(&doc, 0);
    assert_eq!(times, [0., 0.5, 1., 1.5, 2.]);
    assert_eq!(values, [40., 50., 60., 70., 80.].map(|mm| fov(mm, aspect)));
    assert_eq!(clip["samplers"][1]["interpolation"], "STEP");
    let (times, values) = samples(&doc, 1);
    assert_eq!(times, [0., 0.5, 1., 1.25, 1.5, 2.]);
    assert_eq!(values, [35., 35., 35., 80., 80., 80.].map(|mm| fov(mm, aspect)));
}

#[test]
fn mixed_zoom_holds_to_the_last_instant_and_readback_detects_corruption() {
    let mut scene = scene();
    scene.animations.push(track(
        "main",
        AnimChannel::CameraLens,
        &[
            (10., 30., Easing::Step),
            (11.5, 50., Easing::EaseIn),
            (13.5, 82., Easing::Linear),
        ],
    ));
    let bytes = export_glb_bytes(&scene).unwrap();
    let mut doc = Doc::parse(&bytes, None).unwrap();
    assert!(verify(&doc, &scene).issues.is_empty());
    let (times, values) = samples(&doc, 0);
    let before = f64::from(f32::from_bits(0.75f32.to_bits() - 1));
    assert_eq!(times, [0., 0.5, before, 0.75, 1., 1.5, 1.75, 2.]);
    assert_eq!(
        values,
        [30., 30., 30., 50., 52., 68., 82., 82.].map(|mm| fov(mm, 4. / 3.))
    );
    let check = |doc: &Doc<'_>, what: &str| {
        let report = verify(doc, &scene);
        assert!(report.issues.iter().any(|e| e.contains(what)), "{report:?}");
    };
    doc.json["animations"][0]["channels"][0]["target"]["node"] = json!(1);
    check(&doc, "omit node");
    let mut doc = Doc::parse(&bytes, None).unwrap();
    doc.json["cameras"][0]["perspective"]["yfov"] = json!(1.);
    check(&doc, "projection");
    let mut doc = Doc::parse(&bytes, None).unwrap();
    doc.json["extensionsRequired"] = json!(["KHR_animation_pointer"]);
    check(&doc, "declaration");
    let mut doc = Doc::parse(&bytes, None).unwrap();
    let output = idx(&doc.json["animations"][0]["samplers"][0], "output").unwrap();
    let view = idx(&doc.json["accessors"][output], "bufferView").unwrap();
    let offset = idx(&doc.json["bufferViews"][view], "byteOffset").unwrap() + 4 * 4;
    doc.buffers[0].to_mut()[offset..offset + 4].copy_from_slice(&0.5f32.to_le_bytes());
    check(&doc, "wrong output");
}

#[test]
fn static_holds_and_focus_only_keep_extras_without_pointer_and_dense_bakes_are_bounded() {
    let mut scene = scene();
    scene.animations.push(track(
        "main",
        AnimChannel::CameraFocus,
        &[(10., 1., Easing::Linear), (14., 3., Easing::Linear)],
    ));
    for keys in [
        vec![],
        vec![(12., 50., Easing::Linear)],
        vec![(8., 35., Easing::Linear), (10., 55., Easing::Linear)],
        vec![(8., 35., Easing::Step), (16., 55., Easing::Linear)],
    ] {
        scene.animations.truncate(1);
        scene.animations.push(track("main", AnimChannel::CameraLens, &keys));
        let bytes = export_glb_bytes(&scene).unwrap();
        let doc = Doc::parse(&bytes, None).unwrap();
        assert!(doc.json.get("animations").is_none());
        assert!(!arr(&doc.json, "extensionsUsed").contains(&json!("KHR_animation_pointer")));
        assert_eq!(
            doc.json["cameras"][0]["extras"]["neoblenderOptics"]["focusDistance"],
            1.
        );
        assert!(verify(&doc, &scene).issues.is_empty());
    }
    scene.timeline.end_frame = u32::MAX;
    assert!(export_glb_bytes(&scene)
        .unwrap_err()
        .contains("camera animation exceeds"));
}

#[test]
fn zoom_keeps_auto_framed_pose_and_roll_uses_animated_up() {
    let mut scene = scene();
    scene.cameras[0] = Camera::auto_framed_default();
    scene.cameras.push(Camera {
        id: "overhead".into(),
        position: [0., 0., 4.],
        target: [0.; 3],
        up_keys: vec![
            Keyframe {
                frame: 10.,
                value: [0., 1., 0.],
                easing: Easing::Linear,
            },
            Keyframe {
                frame: 14.,
                value: [1., 0., 0.],
                easing: Easing::Linear,
            },
        ],
        ..Camera::default()
    });
    scene.animations.push(track(
        "main",
        AnimChannel::CameraLens,
        &[(10., 20., Easing::Linear), (14., 60., Easing::Linear)],
    ));
    let bytes = export_glb_bytes(&scene).unwrap();
    let doc = Doc::parse(&bytes, None).unwrap();
    let report = verify(&doc, &scene);
    assert!(report.issues.is_empty(), "{report:?}");
    assert_eq!(report.file_channels, 3);
    let p = neoblender_kernel::evaluate_frame(&scene, 10.).camera_pos;
    assert_eq!(arr(&doc.json["nodes"][1], "translation").len(), 3);
    for (v, expected) in arr(&doc.json["nodes"][1], "translation")
        .iter()
        .zip([p[0], p[2], -p[1]])
    {
        assert!((v.as_f64().unwrap() - expected).abs() < 1e-9);
    }
    let (_, rotations) = samples(&doc, 2);
    assert_ne!(rotations[..4], rotations[16..20]);
    for pair in rotations.chunks_exact(4).collect::<Vec<_>>().windows(2) {
        let dot: f64 = pair[0].iter().zip(pair[1]).map(|(a, b)| a * b).sum();
        assert!(dot >= 0.);
    }

    // If the subject moves, the camera should follow the subject while
    // keeping its original distance, independent of the animated lens.
    scene.cameras.truncate(1);
    scene.animations.push(track(
        "tri",
        AnimChannel::Translation,
        &[(10., 0., Easing::Linear), (14., 4., Easing::Linear)],
    ));
    let bytes = export_glb_bytes(&scene).unwrap();
    let doc = Doc::parse(&bytes, None).unwrap();
    let report = verify(&doc, &scene);
    assert!(report.issues.is_empty(), "{report:?}");
    assert_eq!(report.file_channels, 4);
    let (_, positions) = samples(&doc, 1);
    assert_eq!(positions.len(), 15);
    for (i, position) in positions.chunks_exact(3).enumerate() {
        let d = i as f64;
        for (actual, expected) in position.iter().zip([p[0] + d, p[2] + d, -p[1] - d]) {
            assert!((actual - expected).abs() < 1e-5);
        }
    }
}

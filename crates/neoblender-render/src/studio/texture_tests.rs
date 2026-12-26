use super::*;
use crate::image::hdr_to_rgba8;
use neoblender_ir::{ImageMap, MaterialMaps};

fn map(name: &str) -> ImageMap {
    ImageMap {
        path: name.into(),
        srgb: false,
        nearest: true,
        flip_y: false,
        uv_set: 0,
        channel: 0,
        wrap_s: 33071,
        wrap_t: 33071,
        transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
    }
}

fn unlit(rgb: [f32; 3], alpha: f32) -> Material {
    Material {
        emission: rgb,
        emission_strength: 1.,
        base_color: rgb,
        alpha,
        maps: Some(MaterialMaps {
            unlit: true,
            ..Default::default()
        }),
        ..Material::default()
    }
}

fn face(z: f32, slot: u32) -> PackedTri {
    PackedTri {
        v0: [-1., -1., z],
        e1: [3., 0., 0.],
        e2: [0., 3., 0.],
        n0: [0., 0., 1.],
        n1: [0., 0., 1.],
        n2: [0., 0., 1.],
        uv0: [0., 0.],
        uv1: [1., 0.],
        uv2: [0., 1.],
        extra_uv: [[0.75, 0.5]; 3],
        mat_idx: slot,
        obj_idx: slot,
        ..Default::default()
    }
}

fn center(scene: &Scene, materials: &[Material], tris: &[PackedTri]) -> [u8; 4] {
    sampled_center(scene, materials, tris, StudioSamples::One)
}

fn sampled_center(scene: &Scene, materials: &[Material], tris: &[PackedTri], samples: StudioSamples) -> [u8; 4] {
    let cam = ViewCamera::build_ortho(Vec3::new(0., 0., 4.), Vec3::ZERO, Vec3::Y, 1., 1., 0.1, 12.);
    let opts = StudioOptions {
        width: 65,
        height: 65,
        show_axes: false,
        show_labels: false,
        ssao: false,
        ..Default::default()
    };
    let bounds = Aabb {
        min: Vec3::new(-1., -1., -1.),
        max: Vec3::new(2., 2., 2.),
    };
    let frame = EvaluatedFrame::default();
    let img = render_single_view(
        scene,
        &frame,
        &crate::bvh::Triangles::borrowed(tris),
        None,
        materials,
        &bounds,
        &cam,
        "",
        &opts,
        &StudioResources::with_samples(samples),
        &std::sync::OnceLock::new(),
    );
    let i = (32 * 65 + 32) * 4;
    img.rgba[i..i + 4].try_into().unwrap()
}

#[test]
fn partial_coverage_is_averaged_in_linear_light_at_the_tile_boundary() {
    let scene = Scene::default();
    // Pixel 32 spans [-1/65, 1/65] on the X axis and starts the next
    // tile. A vertical edge at x=0 covers its right half.
    let mut front = face(1., 0);
    front.v0[0] = 0.;
    let back = face(0., 1);
    for samples in [StudioSamples::Four, StudioSamples::Sixteen] {
        for alpha in [1., 0.5] {
            let mats = [unlit([4., 0., 0.], alpha), unlit([0., 1., 0.], 1.)];
            let expected = hdr_to_rgba8([2. * alpha, 1. - 0.5 * alpha, 0.], 1.05);
            for tris in [[front, back], [back, front]] {
                assert_eq!(sampled_center(&scene, &mats, &tris, samples), expected);
            }
        }
    }
}

#[test]
fn masked_texels_resolve_independently_on_a_single_face() {
    let mut scene = Scene::default();
    scene
        .images
        .insert("split", 2, 1, vec![255, 0, 0, 0, 255, 0, 0, 255])
        .unwrap();
    let mut mats = [unlit([1.; 3], 1.), unlit([0., 0., 1.], 1.)];
    let spec = mats[0].maps.as_mut().unwrap();
    spec.base_color = Some(map("split"));
    spec.alpha_test = 0.5;
    let mut face0 = face(1., 0);
    face0.uv1[0] = 1.5;
    for samples in [StudioSamples::Four, StudioSamples::Sixteen] {
        assert_eq!(
            sampled_center(&scene, &mats, &[face0, face(0., 1)], samples),
            hdr_to_rgba8([0.5, 0., 0.5], 1.05)
        );
    }
}

#[test]
fn mask_multiplies_scalar_base_alpha_and_opacity_green_before_depth() {
    let mut scene = Scene::default();
    scene.images.insert("base", 1, 1, vec![255, 0, 0, 128]).unwrap();
    scene.images.insert("opacity", 1, 1, vec![255, 128, 255, 255]).unwrap();
    let mut mats = [unlit([1.; 3], 0.5), unlit([0., 1., 0.], 1.)];
    let spec = mats[0].maps.as_mut().unwrap();
    spec.base_color = Some(map("base"));
    spec.alpha = Some(map("opacity"));
    spec.alpha_test = 0.14;
    let mut tris = [face(1., 0), face(0., 1)];
    for _ in 0..2 {
        assert_eq!(center(&scene, &mats, &tris), hdr_to_rgba8([0., 1., 0.], 1.05));
        tris.reverse();
    }
    mats[0].maps.as_mut().unwrap().alpha_test = 0.12;
    assert_eq!(center(&scene, &mats, &tris), hdr_to_rgba8([1., 0., 0.], 1.05));
    scene.images.insert("base", 1, 1, vec![0, 0, 255, 255]).unwrap();
    assert_eq!(center(&scene, &mats, &tris), hdr_to_rgba8([0., 0., 1.], 1.05));
}

#[test]
fn blend_orders_front_layers_ignores_occluded_hits_and_counts_shared_edges_once() {
    let scene = Scene::default();
    let mats = [
        unlit([1., 0., 0.], 0.5),
        unlit([0., 1., 0.], 0.5),
        unlit([0., 0., 1.], 1.),
    ];
    let mut faces = [face(1., 0), face(-1., 0), face(0.5, 1), face(0., 2), face(1., 0)];
    let want = hdr_to_rgba8([0.5, 0.25, 0.25], 1.05);
    for _ in 0..faces.len() {
        assert_eq!(center(&scene, &mats, &faces), want);
        faces.rotate_left(1);
    }
}

#[test]
fn uv1_and_transform_survive_winding_and_near_clipping() {
    let mut scene = Scene::default();
    scene
        .images
        .insert("art", 2, 1, vec![255, 0, 0, 255, 0, 0, 255, 255])
        .unwrap();
    let mut mat = unlit([1.; 3], 1.);
    let mut tri = face(4.25, 0);
    tri.e1[2] = -5.;
    tri.e2[2] = -5.;
    let mut spec = map("art");
    for _ in 0..2 {
        for (set, offset, rgb) in [(0, 0., [1., 0., 0.]), (1, 0., [0., 0., 1.]), (1, -0.5, [1., 0., 0.])] {
            spec.uv_set = set;
            spec.transform[6] = offset;
            mat.maps.as_mut().unwrap().base_color = Some(spec.clone());
            assert_eq!(
                center(&scene, std::slice::from_ref(&mat), &[tri]),
                hdr_to_rgba8(rgb, 1.05)
            );
        }
        std::mem::swap(&mut tri.e1, &mut tri.e2);
    }
}

#[test]
fn studio_material_channels_match_scalar_values_and_respond_to_normals() {
    let mut scene = Scene::default();
    scene.images.insert("orm", 1, 1, vec![24, 83, 143, 255]).unwrap();
    scene.images.insert("bump", 1, 1, vec![236, 128, 174, 255]).unwrap();
    let mut mapped = Material {
        base_color: [0.45, 0.36, 0.14],
        metallic: 1.,
        roughness: 1.,
        emission_strength: 0.3,
        emission: [0.7, 0.15, 0.2],
        maps: Some(MaterialMaps {
            roughness: Some(map("orm")),
            metallic: Some(map("orm")),
            emissive: Some(map("orm")),
            ..Default::default()
        }),
        ..Default::default()
    };
    let expected = Material {
        metallic: 143. / 255.,
        roughness: 83. / 255.,
        emission: [0.7 * 24. / 255., 0.15 * 83. / 255., 0.2 * 143. / 255.],
        maps: None,
        ..mapped.clone()
    };
    let tris = [face(0., 0)];
    let plain = center(&scene, &[expected], &tris);
    assert_eq!(center(&scene, std::slice::from_ref(&mapped), &tris), plain);
    mapped.maps.as_mut().unwrap().normal = Some(map("bump"));
    assert_ne!(center(&scene, std::slice::from_ref(&mapped), &tris), plain);
    let spec = mapped.maps.as_mut().unwrap();
    spec.normal = None;
    spec.ao = Some(map("orm"));
    spec.ao_indirect_only = true;
    assert_ne!(center(&scene, &[mapped], &tris), plain);
}

#[test]
fn procedural_surfaces_follow_animated_objects_and_baked_texture_coordinates() {
    use neoblender_dsl::SceneSession;
    use neoblender_kernel::evaluate_frame;
    use std::borrow::Cow;

    let mut session = SceneSession::new();
    session
        .eval_script(
            r#"timeline(start=0,end=10)
panel=box(1.72,.22,1.2)|mat("oak",tex="wood",scale=2.4,roughness=.5,color=#ecad61,color2=#522715)
anim(panel,0..10,move=(.1,.2,-.15),rot=(8,-6,22),scale=(1.1,.9,.85))
cam("a",pos=(.3,-3.3,.3),target=(0,0,0),lens=48)"#,
            true,
        )
        .unwrap();
    let mut scene = session.scene;
    let panel = scene.objects["panel"].clone();
    scene.meshes.get_mut(&panel.mesh_id).unwrap().texture_spaces =
        vec![Some(Mat4::from_translation(Vec3::new(0.725, -0.5, 0.125)))];
    let reference = crate::bake::materials(Cow::Borrowed(&scene), 512).unwrap();
    for frame in [0., 5., 10.] {
        let pose = evaluate_frame(&scene, frame);
        let opts = StudioOptions {
            view: StudioView::Camera,
            width: 240,
            height: 160,
            show_axes: false,
            show_labels: false,
            ssao: false,
            ..Default::default()
        };
        let a = render_studio_sampled(&scene, &pose, &opts, StudioSamples::Four);
        let b = render_studio_sampled(&reference, &pose, &opts, StudioSamples::Four);
        let error = a
            .rgba
            .iter()
            .zip(&b.rgba)
            .map(|(a, b)| a.abs_diff(*b) as u64)
            .sum::<u64>() as f64
            / f64::from(a.width * a.height * 3);
        assert!(error < 4., "frame {frame}, RGB MAE {error}");
        assert!(
            a.rgba
                .chunks_exact(4)
                .filter(|rgb| rgb[0] > rgb[2].saturating_add(20))
                .count()
                > 1000
        );
    }
}

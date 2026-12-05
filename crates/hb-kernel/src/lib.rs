pub mod bvh;
pub mod csg;
pub mod kinematics;
pub mod lint;
pub mod modifiers;
pub mod primitives;
pub mod selectors;
pub mod spatial;

pub use bvh::*;
pub use csg::*;
pub use kinematics::*;
pub use lint::*;
pub use modifiers::*;
pub use primitives::*;
pub use selectors::*;
pub use spatial::*;

#[cfg(test)]
mod tests {
    use super::*;
    use hb_ir::*;

    #[test]
    fn primitives_are_watertight_and_exact_volume() {
        let b = make_box(2.0, 3.0, 4.0);
        let st = b.topology_stats();
        assert!(st.watertight, "box must be watertight: {:?}", st);
        assert_eq!(st.non_manifold_edges, 0);
        assert!((st.volume - 24.0).abs() < 1e-6);

        let c = make_cylinder(1.0, 2.0, 32);
        let stc = c.topology_stats();
        assert!(stc.watertight, "cyl must be watertight: {:?}", stc);
        assert_eq!(stc.non_manifold_edges, 0);
        assert!((stc.volume - 2.0 * std::f64::consts::PI).abs() < 0.08);

        let s = make_sphere(1.0, 24, 16);
        let sts = s.topology_stats();
        assert!(sts.watertight, "sphere must be watertight: {:?}", sts);

        let t = make_torus(1.0, 0.3, 24, 16);
        let stt = t.topology_stats();
        assert!(stt.watertight && stt.genus == 1, "torus genus=1: {:?}", stt);

        let cap = make_capsule(0.3, 1.5, 20);
        assert!(cap.topology_stats().watertight);

        let tube = sweep_tube(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.5]], 0.15, 16, false);
        assert!(tube.topology_stats().watertight);
    }

    #[test]
    fn bevel_shell_subsurf_are_watertight() {
        let b = make_box(2.0, 2.0, 2.0);
        let bev1 = bevel_mesh(&b, 0.2, &Selector::All, 1);
        let st1 = bev1.topology_stats();
        assert!(st1.watertight && st1.non_manifold_edges == 0, "chamfer box: {:?}", st1);

        let bev3 = bevel_mesh(&b, 0.2, &Selector::All, 3);
        let st3 = bev3.topology_stats();
        assert!(st3.watertight && st3.non_manifold_edges == 0, "fillet box: {:?}", st3);

        let cyl = make_cylinder(1.0, 2.0, 24);
        let cyl_bev = bevel_mesh(&cyl, 0.12, &Selector::TopRim, 2);
        let stcb = cyl_bev.topology_stats();
        assert!(stcb.watertight && stcb.non_manifold_edges == 0, "cyl top_rim bevel: {:?}", stcb);

        let sh = shell_mesh(&b, 0.15, Some(&Selector::Top));
        let stsh = sh.topology_stats();
        assert!(stsh.watertight && stsh.non_manifold_edges == 0, "open-top shell: {:?}", stsh);

        let sub = subsurf_mesh(&b, 2);
        let stsub = sub.topology_stats();
        assert!(stsub.watertight && stsub.non_manifold_edges == 0, "loop subsurf: {:?}", stsub);
    }

    /// Regression (found by bench/eval): holes cut with >= 56-segment cylinders lost cap triangles because
    /// the BSP stopped splitting at depth 48.
    #[test]
    fn csg_cut_with_fine_cylinders_is_watertight() {
        let plate = make_box(1.2, 0.8, 0.1);
        for segs in [48u32, 56, 64, 96] {
            let hole = make_cylinder(0.2, 0.5, segs);
            let st = csg_boolean(&plate, &hole, CsgOp::Difference).topology_stats();
            assert!(st.watertight && st.non_manifold_edges == 0, "segs={segs}: {st:?}");
            let poly = 0.5 * segs as f64 * 0.04 * (2.0 * std::f64::consts::PI / segs as f64).sin();
            let expected = (1.2 * 0.8 - poly) * 0.1;
            assert!((st.volume - expected).abs() < 1e-3, "segs={segs}: vol {} vs {expected}", st.volume);
        }
    }

    #[test]
    fn csg_difference_and_union_watertight() {
        let plate = make_box(4.0, 2.0, 0.4);
        let hole = make_cylinder(0.5, 1.0, 24);
        let cut = csg_boolean(&plate, &hole, CsgOp::Difference);
        let st = cut.topology_stats();
        let expected_vol = 4.0 * 2.0 * 0.4 - std::f64::consts::PI * 0.25 * 0.4;
        assert!(st.watertight && st.non_manifold_edges == 0, "flange cut watertight: {:?}", st);
        assert!(
            (st.volume - expected_vol).abs() < 0.05,
            "expected vol {:.4}, got {:.4}",
            expected_vol,
            st.volume
        );

        let a = make_box(1.0, 1.0, 1.0);
        let b = make_box(1.0, 1.0, 1.0).transformed(&Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)));
        let u = csg_boolean(&a, &b, CsgOp::Union);
        let stu = u.topology_stats();
        assert!(stu.watertight && stu.non_manifold_edges == 0, "union watertight: {:?}", stu);
        assert!((stu.volume - 1.5).abs() < 0.02, "expected union vol 1.5, got {}", stu.volume);
    }

    #[test]
    fn ik_solver_reaches_target_accurately() {
        let mut scene = Scene::new();
        scene.timeline = Timeline { fps: 30.0, start_frame: 0, end_frame: 30 };
        scene.rigs.insert(
            "arm".into(),
            Rig {
                id: "arm".into(),
                origin: Transform::IDENTITY,
                bones: vec![
                    Bone { name: "upper".into(), parent: None, head: [0.0, 0.0, 0.0], tail: [0.0, 0.0, 1.0], roll_deg: 0.0 },
                    Bone { name: "forearm".into(), parent: Some("upper".into()), head: [0.0, 0.0, 1.0], tail: [0.0, 0.0, 2.0], roll_deg: 0.0 },
                ],
            },
        );
        scene.animations.push(AnimTrack {
            target_id: "arm".into(),
            channel: AnimChannel::IkTarget { tip_bone: "forearm".into() },
            keyframes: vec![
                Keyframe { frame: 0.0, value: [0.0, 0.0, 2.0], easing: Easing::Linear },
                Keyframe { frame: 30.0, value: [1.0, 0.5, 1.0], easing: Easing::Linear },
            ],
        });
        let ev = evaluate_frame(&scene, 30.0);
        let (_, _, tail) = ev.bone_world[&("arm".into(), "forearm".into())];
        let err = (Vec3::from_array(tail) - Vec3::new(1.0, 0.5, 1.0)).length();
        assert!(err < 1e-3, "IK tip error too large: {}", err);
    }
}

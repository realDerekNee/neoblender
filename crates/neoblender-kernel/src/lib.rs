//! Pure-Rust double-precision 3D modeling, kinematics, and geometry verification kernel (`neoblender-kernel`).
//!
//! Provides watertight primitives, semantic edge/face selectors, dual-BVH localized CSG booleans,
//! multi-loop watertight bevels (including planar faces with CSG holes), even-thickness shelling,
//! flat-sorted Loop subdivision, FK/IK (Blender legacy IK solver) and constraint evaluation, relational placement,
//! deterministic topology/framing/temporal lint, export checks (general / game / print), exact measurements,
//! verification of declared expectations (`expect(...)`), and lights placed by role (light rig) or by effect
//! (highlight / direct / shadow).

pub mod bvh;
pub mod check;
pub mod csg;
pub mod expect;
mod ik;
pub mod kinematics;
pub mod light_rig;
pub mod lint;
pub mod measure;
pub mod modifiers;
pub mod primitives;
pub mod selectors;
pub mod shot;
pub mod smoke;
pub mod spatial;

pub use bvh::*;
pub use check::*;
pub use csg::*;
pub use expect::*;
pub use kinematics::*;
pub use light_rig::*;
pub use lint::*;
pub use measure::*;
pub use modifiers::*;
pub use primitives::*;
pub use selectors::*;
pub use spatial::*;

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_ir::*;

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
        assert!(
            stcb.watertight && stcb.non_manifold_edges == 0,
            "cyl top_rim bevel: {:?}",
            stcb
        );

        let sh = shell_mesh(&b, 0.15, Some(&Selector::Top));
        let stsh = sh.topology_stats();
        assert!(
            stsh.watertight && stsh.non_manifold_edges == 0,
            "open-top shell: {:?}",
            stsh
        );

        let sub = subsurf_mesh(&b, 2);
        let stsub = sub.topology_stats();
        assert!(
            stsub.watertight && stsub.non_manifold_edges == 0,
            "loop subsurf: {:?}",
            stsub
        );
    }

    /// Regression (hs03): `shell(0.03, open="top")` on a 64-segment cylinder made the wall 0.045 m thick at
    /// the bottom rim, because the inner vertex was pushed along a triangle-count-weighted normal. The wall must
    /// be the requested thickness everywhere (Blender Solidify, even thickness).
    #[test]
    fn shell_has_even_thickness() {
        let t = 0.03;
        for segs in [16u32, 64, 256] {
            let (r, h) = (0.4, 0.8);
            let cup = shell_mesh(&make_cylinder(r, h, segs), t, Some(&Selector::Top));
            let st = cup.topology_stats();
            assert!(st.watertight && st.non_manifold_edges == 0, "cup segs={segs}: {st:?}");
            // Every inner vertex is exactly t inside the nearest side facet (or the floor) of the outer prism.
            let n = segs as f64;
            let apothem = r * (std::f64::consts::PI / n).cos();
            let used: std::collections::BTreeSet<u32> = cup.indices.iter().flatten().copied().collect();
            let mut inner = 0;
            for p in used.iter().map(|&i| cup.positions[i as usize]) {
                let side = (0..segs)
                    .map(|k| {
                        let a = 2.0 * std::f64::consts::PI * (k as f64 + 0.5) / n;
                        apothem - (p[0] * a.cos() + p[1] * a.sin())
                    })
                    .fold(f64::MAX, f64::min);
                let floor = p[2] + h / 2.0;
                if side > 1e-9 && floor > 1e-9 {
                    inner += 1;
                    if side < 0.5 * r {
                        assert!((side - t).abs() < 1e-9, "segs={segs}: side wall {side} at {p:?}");
                    }
                    assert!(
                        (floor - t).abs() < 1e-9 || (p[2] - h / 2.0).abs() < 1e-9,
                        "segs={segs}: floor {floor} at {p:?}"
                    );
                }
            }
            assert_eq!(inner, 2 * segs as usize + 1, "segs={segs}");
            let area = |a: f64| n * a * a * (std::f64::consts::PI / n).tan();
            let expected = area(apothem) * h - area(apothem - t) * (h - t);
            assert!(
                (st.volume - expected).abs() < 1e-9,
                "segs={segs}: vol {} vs {expected}",
                st.volume
            );
        }
        // Boxes: open top and closed.
        let (w, d, h, t) = (1.0, 0.6, 0.5, 0.05);
        let open = shell_mesh(&make_box(w, d, h), t, Some(&Selector::Top)).topology_stats();
        assert!(
            (open.volume - (w * d * h - (w - 2.0 * t) * (d - 2.0 * t) * (h - t))).abs() < 1e-9,
            "{open:?}"
        );
        let closed = shell_mesh(&make_box(w, d, h), t, None).topology_stats();
        assert!(
            (closed.volume - (w * d * h - (w - 2.0 * t) * (d - 2.0 * t) * (h - 2.0 * t))).abs() < 1e-9,
            "{closed:?}"
        );
        // A reflex (L-shaped) extrusion keeps every face t away from its offset.
        let l = extrude_polygon(
            &[[0.0, 0.0], [0.6, 0.0], [0.6, 0.1], [0.1, 0.1], [0.1, 0.5], [0.0, 0.5]],
            0.3,
        );
        let lst = shell_mesh(&l, 0.02, None).topology_stats();
        let inner_area = 0.56 * 0.06 + 0.06 * 0.4; // (0.02..0.58 x 0.02..0.08) + (0.02..0.08 x 0.08..0.48)
        assert!(
            (lst.volume - (0.1 * 0.3 - inner_area * 0.26)).abs() < 1e-9,
            "L shell: {lst:?}"
        );
    }

    /// Regression (found by bench/eval): holes cut with >= 56-segment cylinders lost cap triangles because
    /// the BSP stopped splitting at depth 48. 128 segments then left 1 open edge and 256 left sliver seams
    /// (`nm`/`bnd` in the hundreds), because the T-junction repair spliced vertices up to 2e-4 off an edge,
    /// more than the facet features of such fine holes.
    #[test]
    fn csg_cut_with_fine_cylinders_is_watertight() {
        let plate = make_box(1.2, 0.8, 0.1);
        for segs in [48u32, 56, 64, 96, 128, 160, 192, 256, 384, 512] {
            let hole = make_cylinder(0.2, 0.5, segs);
            let st = csg_boolean(&plate, &hole, CsgOp::Difference).topology_stats();
            assert!(st.watertight && st.non_manifold_edges == 0, "segs={segs}: {st:?}");
            let poly = 0.5 * segs as f64 * 0.04 * (2.0 * std::f64::consts::PI / segs as f64).sin();
            let expected = (1.2 * 0.8 - poly) * 0.1;
            assert!(
                (st.volume - expected).abs() < 1e-6,
                "segs={segs}: vol {} vs {expected}",
                st.volume
            );
        }
        // Smaller, off-centre, rotated and tilted holes.
        for (r, segs, t, rot) in [
            (0.05, 128u32, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            (0.05, 256, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            (0.13, 256, [0.31, -0.17, 0.0], [0.0, 0.0, 7.0]),
            (0.13, 256, [0.1, 0.05, 0.0], [17.0, 9.0, 0.0]),
        ] {
            let hole = make_cylinder(r, 0.5, segs).transformed(&Mat4::from_trs(
                Vec3::from_array(t),
                Quat::from_euler_xyz_deg(rot),
                Vec3::splat(1.0),
            ));
            let cut = csg_boolean(&plate, &hole, CsgOp::Difference).topology_stats();
            let int = csg_boolean(&plate, &hole, CsgOp::Intersect).topology_stats();
            assert!(
                cut.watertight && int.watertight,
                "r={r} segs={segs} t={t:?} rot={rot:?}: {cut:?} {int:?}"
            );
            let total = cut.volume + int.volume;
            assert!(
                (total - 1.2 * 0.8 * 0.1).abs() < 1e-6,
                "r={r} segs={segs}: cut + intersect = {total}"
            );
        }
        // A cup: cavity with the same segment count as the outer wall (hs03 used a 48-segment cavity because
        // a 64-segment one left an open mesh).
        for segs in [64u32, 128, 256] {
            let cavity = make_cylinder(0.37, 0.8, segs).transformed(&Mat4::from_translation(Vec3::new(0.0, 0.0, 0.03)));
            let st = csg_boolean(&make_cylinder(0.4, 0.8, segs), &cavity, CsgOp::Difference).topology_stats();
            assert!(st.watertight, "cup segs={segs}: {st:?}");
        }
    }

    /// Regression (hs06): an extruded L-bracket with two small holes left `TOPO nm=2 bnd=4`; the corners of
    /// the 32-segment, r = 0.025 hole sit ~2e-4 from the neighbouring facets' lines.
    #[test]
    fn csg_cut_extruded_bracket_is_watertight() {
        let pts = [[0.0, 0.0], [0.6, 0.0], [0.6, 0.1], [0.1, 0.1], [0.1, 0.5], [0.0, 0.5]];
        let mut m = extrude_polygon(&pts, 0.05).transformed(&Mat4::from_translation(Vec3::new(0.0, 0.0, 0.025)));
        let area = 0.6 * 0.1 + 0.1 * 0.4;
        let hole = make_cylinder(0.025, 0.2, 32);
        let hole_area = 0.5 * 32.0 * 0.025f64.powi(2) * (2.0 * std::f64::consts::PI / 32.0).sin();
        for at in [[0.35, 0.05, 0.025], [0.05, 0.3, 0.025]] {
            m = csg_boolean(
                &m,
                &hole.transformed(&Mat4::from_translation(Vec3::from_array(at))),
                CsgOp::Difference,
            );
            let st = m.topology_stats();
            assert!(
                st.watertight && st.non_manifold_edges == 0,
                "after hole at {at:?}: {st:?}"
            );
        }
        let expected = (area - 2.0 * hole_area) * 0.05;
        assert!((m.topology_stats().volume - expected).abs() < 1e-8);
    }

    #[test]
    fn csg_difference_and_union_watertight() {
        let plate = make_box(4.0, 2.0, 0.4);
        let hole = make_cylinder(0.5, 1.0, 24);
        let cut = csg_boolean(&plate, &hole, CsgOp::Difference);
        let st = cut.topology_stats();
        let expected_vol = 4.0 * 2.0 * 0.4 - std::f64::consts::PI * 0.25 * 0.4;
        assert!(
            st.watertight && st.non_manifold_edges == 0,
            "flange cut watertight: {:?}",
            st
        );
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
        assert!(
            stu.watertight && stu.non_manifold_edges == 0,
            "union watertight: {:?}",
            stu
        );
        assert!(
            (stu.volume - 1.5).abs() < 0.02,
            "expected union vol 1.5, got {}",
            stu.volume
        );
    }

    /// Regression (an05): `ik()` rotated every bone up to the root, so the base of a 3-bone arm tilted ~8 deg
    /// and its mesh dipped below the ground. `chain` limits the solver to the last N bones (Blender's
    /// chain_count); 0 keeps the whole chain.
    #[test]
    fn ik_chain_length_pins_bones_above_the_chain() {
        let mut scene = Scene::new();
        scene.timeline = Timeline {
            fps: 30.0,
            start_frame: 0,
            end_frame: 40,
        };
        let bone = |name: &str, parent: Option<&str>, head: [f64; 3], tail: [f64; 3]| Bone {
            name: name.into(),
            parent: parent.map(Into::into),
            head,
            tail,
            roll_deg: 0.0,
        };
        scene.rigs.insert(
            "arm".into(),
            Rig {
                id: "arm".into(),
                origin: Transform::IDENTITY,
                bones: vec![
                    bone("base", None, [0.0, 0.0, 0.0], [0.0, 0.0, 0.4]),
                    bone("upper", Some("base"), [0.0, 0.0, 0.4], [0.0, 0.0, 1.2]),
                    bone("forearm", Some("upper"), [0.0, 0.0, 1.2], [0.0, 0.7, 1.2]),
                ],
            },
        );
        let target = [0.5, 0.5, 0.6];
        let solve = |chain: u32| {
            let mut sc = scene.clone();
            sc.animations.push(AnimTrack {
                target_id: "arm".into(),
                channel: AnimChannel::IkTarget {
                    tip_bone: "forearm".into(),
                    chain,
                },
                keyframes: vec![
                    Keyframe {
                        frame: 0.0,
                        value: [0.0, 0.7, 1.2],
                        easing: Easing::Linear,
                    },
                    Keyframe {
                        frame: 40.0,
                        value: target,
                        easing: Easing::Linear,
                    },
                ],
            });
            evaluate_frame(&sc, 40.0).bone_world
        };
        let tilt_deg = |bw: &std::collections::BTreeMap<(String, String), (Mat4, [f64; 3], [f64; 3])>| {
            let (_, h, t) = bw[&("arm".into(), "base".into())];
            let d = (Vec3::from_array(t) - Vec3::from_array(h)).normalized();
            d.z.clamp(-1.0, 1.0).acos().to_degrees()
        };
        let tip_err = |bw: &std::collections::BTreeMap<(String, String), (Mat4, [f64; 3], [f64; 3])>| {
            (Vec3::from_array(bw[&("arm".into(), "forearm".into())].2) - Vec3::from_array(target)).length()
        };

        let whole = solve(0);
        assert!(
            tilt_deg(&whole) > 1.0,
            "whole chain moves the base: {}",
            tilt_deg(&whole)
        );
        assert!(tip_err(&whole) < 1e-3);

        let two = solve(2);
        assert!(
            tilt_deg(&two) < 1e-9,
            "chain=2 keeps the base upright: {}",
            tilt_deg(&two)
        );
        let (_, base_head, base_tail) = two[&("arm".into(), "base".into())];
        assert_eq!(base_head, [0.0, 0.0, 0.0]);
        assert!((Vec3::from_array(base_tail) - Vec3::new(0.0, 0.0, 0.4)).length() < 1e-12);
        assert_eq!(
            two[&("arm".into(), "upper".into())].1,
            base_tail,
            "chain starts at the base's tail"
        );
        assert!(
            tip_err(&two) < 1e-3,
            "chain=2 still reaches the target: {}",
            tip_err(&two)
        );

        // chain=1 only aims the forearm; chain >= depth is the whole chain.
        let one = solve(1);
        assert!(tilt_deg(&one) < 1e-9);
        assert_eq!(one[&("arm".into(), "upper".into())].2, [0.0, 0.0, 1.2]);
        let (_, fh, ft) = one[&("arm".into(), "forearm".into())];
        let aim = (Vec3::from_array(ft) - Vec3::from_array(fh)).normalized();
        let want = (Vec3::from_array(target) - Vec3::from_array(fh)).normalized();
        assert!(aim.dot(want) > 1.0 - 1e-9);
        let three = solve(3);
        assert_eq!(three, whole);
        println!(
            "an05 base tilt: chain=0 {:.2} deg, chain=2 {:.2} deg",
            tilt_deg(&whole),
            tilt_deg(&two)
        );
    }

    #[test]
    fn ik_solver_reaches_target_accurately() {
        let mut scene = Scene::new();
        scene.timeline = Timeline {
            fps: 30.0,
            start_frame: 0,
            end_frame: 30,
        };
        scene.rigs.insert(
            "arm".into(),
            Rig {
                id: "arm".into(),
                origin: Transform::IDENTITY,
                bones: vec![
                    Bone {
                        name: "upper".into(),
                        parent: None,
                        head: [0.0, 0.0, 0.0],
                        tail: [0.0, 0.0, 1.0],
                        roll_deg: 0.0,
                    },
                    Bone {
                        name: "forearm".into(),
                        parent: Some("upper".into()),
                        head: [0.0, 0.0, 1.0],
                        tail: [0.0, 0.0, 2.0],
                        roll_deg: 0.0,
                    },
                ],
            },
        );
        scene.animations.push(AnimTrack {
            target_id: "arm".into(),
            channel: AnimChannel::IkTarget {
                tip_bone: "forearm".into(),
                chain: 0,
            },
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [0.0, 0.0, 2.0],
                    easing: Easing::Linear,
                },
                Keyframe {
                    frame: 30.0,
                    value: [1.0, 0.5, 1.0],
                    easing: Easing::Linear,
                },
            ],
        });
        let ev = evaluate_frame(&scene, 30.0);
        let (_, _, tail) = ev.bone_world[&("arm".into(), "forearm".into())];
        let err = (Vec3::from_array(tail) - Vec3::new(1.0, 0.5, 1.0)).length();
        assert!(err < 1e-3, "IK tip error too large: {}", err);
    }

    #[test]
    fn spline_slerp_extrapolation_and_constraints() {
        // Catmull-Rom passes smoothly through control keys without kinks
        let spline = AnimTrack {
            target_id: "p".into(),
            channel: AnimChannel::Translation,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [0.0, 0.0, 0.0],
                    easing: Easing::CatmullRom,
                },
                Keyframe {
                    frame: 10.0,
                    value: [1.0, 1.0, 0.0],
                    easing: Easing::CatmullRom,
                },
                Keyframe {
                    frame: 20.0,
                    value: [2.0, 0.0, 0.0],
                    easing: Easing::CatmullRom,
                },
            ],
        };
        let mid = spline.sample(10.0).unwrap();
        assert!((mid[0] - 1.0).abs() < 1e-9 && (mid[1] - 1.0).abs() < 1e-9);
        let q1 = spline.sample(5.0).unwrap();
        assert!(q1[1] > 0.5 && q1[1] < 1.0, "expected smooth arch, got {:?}", q1);
        // Cycle & PingPong extrapolation
        let cyc = spline.sample_extrapolated(30.0, Extrapolation::Cycle).unwrap();
        assert!((cyc[0] - 1.0).abs() < 1e-6);
        let pp = spline.sample_extrapolated(30.0, Extrapolation::PingPong).unwrap();
        assert!((pp[0] - 1.0).abs() < 1e-6 && (pp[1] - 1.0).abs() < 1e-6);

        // SLERP shortest arc from 350 deg to 10 deg passes through 0 deg, not 180 deg
        let rot_track = AnimTrack {
            target_id: "r".into(),
            channel: AnimChannel::RotationDeg,
            keyframes: vec![
                Keyframe {
                    frame: 0.0,
                    value: [0.0, 0.0, 350.0],
                    easing: Easing::Slerp,
                },
                Keyframe {
                    frame: 10.0,
                    value: [0.0, 0.0, 10.0],
                    easing: Easing::Slerp,
                },
            ],
        };
        let rmid = rot_track.sample(5.0).unwrap();
        assert!(rmid[2].abs() < 1e-6, "SLERP midpoint should be ~0 deg, got {:?}", rmid);

        // Object constraints + IK pole + bone rotation limit
        let mut scene = Scene::new();
        scene.meshes.insert("m".into(), make_box(0.2, 0.2, 0.2));
        scene.objects.insert(
            "target".into(),
            SceneObject {
                id: "target".into(),
                mesh_id: "m".into(),
                material_id: "studio_clay".into(),
                transform: Transform {
                    translation: [3.0, 4.0, 0.0],
                    ..Transform::IDENTITY
                },
                parent: None,
                rig_attach: None,
                visible: true,
                tags: vec![],
                collection: "Scene".into(),
            },
        );
        scene.objects.insert(
            "tracker".into(),
            SceneObject {
                id: "tracker".into(),
                mesh_id: "m".into(),
                material_id: "studio_clay".into(),
                transform: Transform::IDENTITY,
                parent: None,
                rig_attach: None,
                visible: true,
                tags: vec![],
                collection: "Scene".into(),
            },
        );
        scene.objects.insert(
            "clamped".into(),
            SceneObject {
                id: "clamped".into(),
                mesh_id: "m".into(),
                material_id: "studio_clay".into(),
                transform: Transform::IDENTITY,
                parent: None,
                rig_attach: None,
                visible: true,
                tags: vec![],
                collection: "Scene".into(),
            },
        );
        scene.constraints.push(Constraint::LookAt {
            object_id: "tracker".into(),
            target_id: "target".into(),
            aim_axis: [0.0, 1.0, 0.0],
            up_axis: [0.0, 0.0, 1.0],
            influence: 1.0,
        });
        scene.constraints.push(Constraint::CopyLocation {
            object_id: "clamped".into(),
            target_id: "target".into(),
            offset: [0.0, 0.0, 1.0],
            influence: 1.0,
        });
        scene.constraints.push(Constraint::LimitLocation {
            object_id: "clamped".into(),
            min: [-1.0, -1.0, 0.0],
            max: [2.0, 2.0, 0.5],
        });
        scene.rigs.insert(
            "arm".into(),
            Rig {
                id: "arm".into(),
                origin: Transform::IDENTITY,
                bones: vec![
                    Bone {
                        name: "upper".into(),
                        parent: None,
                        head: [0.0, 0.0, 0.0],
                        tail: [0.0, 0.0, 1.0],
                        roll_deg: 0.0,
                    },
                    // Rest chain bent towards -Y: a perfectly straight chain cannot bend in Blender's
                    // solver (nor in NeoBlender's, which reproduces it), so the pole needs a bend to turn.
                    Bone {
                        name: "forearm".into(),
                        parent: Some("upper".into()),
                        head: [0.0, 0.0, 1.0],
                        tail: [0.0, -0.3, 1.9],
                        roll_deg: 0.0,
                    },
                ],
            },
        );
        scene.animations.push(AnimTrack {
            target_id: "arm".into(),
            channel: AnimChannel::IkTarget {
                tip_bone: "forearm".into(),
                chain: 0,
            },
            keyframes: vec![Keyframe {
                frame: 0.0,
                value: [0.0, 0.0, 1.2],
                easing: Easing::Linear,
            }],
        });
        scene.constraints.push(Constraint::IkPoleTarget {
            rig_id: "arm".into(),
            tip_bone: "forearm".into(),
            pole: [0.0, 5.0, 0.6],
        });

        let ev = evaluate_frame(&scene, 0.0);
        let tm = ev.object_world["tracker"];
        let aimed = tm.transform_vector(Vec3::Y).normalized();
        let expected = Vec3::new(3.0, 4.0, 0.0).normalized();
        assert!(
            aimed.dot(expected) > 0.9999,
            "LookAt failed: {:?} vs {:?}",
            aimed,
            expected
        );
        let cm = ev.object_world["clamped"];
        assert!(
            (cm.cols[3][0] - 2.0).abs() < 1e-9
                && (cm.cols[3][1] - 2.0).abs() < 1e-9
                && (cm.cols[3][2] - 0.5).abs() < 1e-9
        );
        let (_, _, elbow) = ev.bone_world[&("arm".into(), "upper".into())];
        assert!(
            elbow[1] > 0.2,
            "IK pole target +Y should bend elbow toward +Y, got {:?}",
            elbow
        );
        let (_, _, tip) = ev.bone_world[&("arm".into(), "forearm".into())];
        assert!(
            (Vec3::from_array(tip) - Vec3::new(0.0, 0.0, 1.2)).length() < 1e-3,
            "IK tip should reach the target, got {tip:?}"
        );
    }

    #[test]
    fn bevel_after_csg_holes_is_watertight_and_creates_fillets() {
        let plate = make_box(1.0, 0.8, 0.14);
        let hole = make_cylinder(0.18, 0.30, 32);
        let holed = csg_boolean(&plate, &hole, CsgOp::Difference);
        assert!(holed.topology_stats().watertight, "CSG holed plate must be watertight");
        let beveled = bevel_mesh(&holed, 0.015, &Selector::TopRim, 3);
        let rep = beveled.topology_stats();
        assert!(
            rep.watertight && rep.non_manifold_edges == 0,
            "Bevel after CSG hole cut must be watertight: {:?}",
            rep
        );
        // Verify true 3-segment fillet arcs exist at intermediate Z heights along the beveled top rim
        // (and volume cleanly decreases as material is removed by the chamfer/fillet).
        let mid_z_verts = beveled
            .positions
            .iter()
            .filter(|p| p[2] > 0.056 && p[2] < 0.0695)
            .count();
        assert!(
            mid_z_verts >= 36,
            "Expected rounded fillet arc vertices on outer + hole top rims, got {mid_z_verts}"
        );
        assert!(
            rep.volume < holed.topology_stats().volume - 1e-4,
            "Bevel should remove top-rim volume (before={}, after={})",
            holed.topology_stats().volume,
            rep.volume
        );
    }

    #[test]
    fn csg_dense_sphere_cube_double_cut_closes_paired_seam() {
        let sphere = make_sphere(0.6, 48, 32);
        let box_mesh = make_box(0.9, 0.9, 0.9);
        let cylinder = make_cylinder(0.32, 1.4, 48);
        let cross = cylinder.transformed(&Mat4::from_trs(
            Vec3::ZERO,
            Quat::from_euler_xyz_deg([90.0, 0.0, 0.0]),
            Vec3::ONE,
        ));
        let part = csg_boolean(
            &csg_boolean(
                &csg_boolean(&sphere, &box_mesh, CsgOp::Intersect),
                &cylinder,
                CsgOp::Difference,
            ),
            &cross,
            CsgOp::Difference,
        );
        let stats = part.topology_stats();
        assert!(
            stats.watertight && stats.non_manifold_edges == 0 && stats.degenerate_tris == 0,
            "{stats:?}"
        );
        assert!((0.2668..0.2670).contains(&stats.volume), "Volume change: {stats:?}");
    }

    #[test]
    fn csg_sphere_cube_intersect_and_double_cut_watertight() {
        let s = make_sphere(0.6, 32, 20);
        let b = make_box(0.9, 0.9, 0.9);
        let c1 = make_cylinder(0.28, 1.4, 32);
        let c2 = make_cylinder(0.28, 1.4, 32).transformed(&Mat4::from_trs(
            Vec3::ZERO,
            Quat::from_euler_xyz_deg([90.0, 0.0, 0.0]),
            Vec3::ONE,
        ));
        let part = csg_boolean(
            &csg_boolean(&csg_boolean(&s, &b, CsgOp::Intersect), &c1, CsgOp::Difference),
            &c2,
            CsgOp::Difference,
        );
        let rep = part.topology_stats();
        assert!(
            rep.watertight && rep.non_manifold_edges == 0,
            "Complex 3-op CSG must be watertight: {:?}",
            rep
        );
        assert!(rep.volume > 0.15);
    }
}

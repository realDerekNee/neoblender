pub mod ast;
pub mod eval;
pub mod lexer;
pub mod parser;

pub use eval::SceneSession;
pub use parser::parse;

#[cfg(test)]
mod tests {
    use super::*;
    use hb_kernel::{analyze_scene_lint, evaluate_frame};

    #[test]
    fn eval_all_showcase_scripts_cleanly() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        for name in [
            "01_precision_flange.hb",
            "02_studio_product_turntable.hb",
            "03_robot_arm_ik.hb",
            "04_architectural_pavilion.hb",
        ] {
            let src = std::fs::read_to_string(dir.join(name)).expect(name);
            let mut session = SceneSession::new();
            let (summary, _) = session.eval_script(&src, true).unwrap_or_else(|e| panic!("{}: {}", name, e));
            assert!(summary.object_count >= 4, "{}: expected >=4 objs", name);
            assert!(summary.total_tris > 100, "{}: expected >100 tris", name);
            let lint = analyze_scene_lint(&session.scene, true);
            for p in &lint.parts {
                assert!(p.stats.watertight, "{} part '{}' not watertight: {:?}", name, p.id, p.stats);
                assert_eq!(p.stats.non_manifold_edges, 0, "{} part '{}' non-manifold", name, p.id);
            }
        }
    }

    #[test]
    fn transactional_snapshot_rollback_and_delta_observe() {
        let mut s = SceneSession::new();
        let (sum1, _) = s.eval_script(r#"a = box(1,1,1) | ground() | mat("gold")"#, true).unwrap();
        assert_eq!(sum1.object_count, 1);
        s.snapshot("v1");

        let (sum2, diff2) = s.eval_script(r#"b = sphere(0.5) | on(a) | mat("clear_glass")"#, false).unwrap();
        assert_eq!(sum2.object_count, 2);
        assert_eq!(diff2.added, vec!["b".to_string()]);
        assert_eq!(diff2.unchanged_count, 1);

        s.rollback("v1").unwrap();
        let (sum3, _) = s.observe_delta();
        assert_eq!(sum3.object_count, 1);
    }

    #[test]
    fn error_scent_suggests_nearest_operator() {
        let mut s = SceneSession::new();
        let err = s.eval_script("a = box(1,1,1) | bevl(0.1)", true).unwrap_err();
        assert!(err.contains("bevel"), "expected suggestion for 'bevel', got: {}", err);
    }

    /// `ik(..., chain=N)` (an05): the base bone stays upright with chain=2; `chain` belongs to the tip's whole IK
    /// track, so a later ik() without it keeps the value; bad values are errors.
    #[test]
    fn ik_chain_argument() {
        let rig = r#"timeline(fps=30, frames=60)
rig("arm") {
  bone("base", head=(0, 0, 0), tail=(0, 0, 0.4))
  bone("upper", parent="base", tail=(0, 0, 1.2))
  bone("forearm", parent="upper", tail=(0, 0.7, 1.2))
}
"#;
        let base_tilt = |src: &str, frame: f64| {
            let mut s = SceneSession::new();
            s.eval_script(&format!("{rig}{src}"), true).unwrap();
            let ev = evaluate_frame(&s.scene, frame);
            let (_, h, t) = ev.bone_world[&("arm".into(), "base".into())];
            let d = hb_ir::Vec3::from_array(t) - hb_ir::Vec3::from_array(h);
            (d.x * d.x + d.y * d.y).sqrt()
        };
        let reach = r#"ik("arm", tip="forearm", 0..40, from=(0, 0.7, 1.2), to=(0.5, 0.5, 0.6), ease="linear""#;
        assert!(base_tilt(&format!("{reach})"), 40.0) > 0.01, "default chain=0 moves the base");
        assert!(base_tilt(&format!("{reach}, chain=2)"), 40.0) < 1e-12);
        let two_legs = format!("{reach}, chain=2)\nik(\"arm\", tip=\"forearm\", 40..60, from=(0.5, 0.5, 0.6), to=(-0.4, 0.5, 0.8))");
        assert!(base_tilt(&two_legs, 50.0) < 1e-12, "second ik() keeps chain=2");
        let mut s = SceneSession::new();
        let err = s.eval_script(&format!("{rig}{reach}, chain=-1)"), true).unwrap_err();
        assert!(err.contains("chain"), "{err}");
    }

    #[test]
    fn robot_arm_ik_evaluates_along_timeline() {
        let src = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/03_robot_arm_ik.hb"),
        ).unwrap();
        let mut s = SceneSession::new();
        s.eval_script(&src, true).unwrap();
        let f0 = evaluate_frame(&s.scene, 0.0);
        let f30 = evaluate_frame(&s.scene, 30.0);
        let (_, _, tip0) = f0.bone_world[&("robot_arm".into(), "forearm".into())];
        let (_, _, tip30) = f30.bone_world[&("robot_arm".into(), "forearm".into())];
        let d0 = (hb_ir::Vec3::from_array(tip0) - hb_ir::Vec3::new(0.0, 0.65, 1.25)).length();
        let d30 = (hb_ir::Vec3::from_array(tip30) - hb_ir::Vec3::new(0.55, 0.65, 0.42)).length();
        assert!(d0 < 1e-2, "f0 tip err={}", d0);
        assert!(d30 < 1e-2, "f30 tip err={}", d30);
    }
}

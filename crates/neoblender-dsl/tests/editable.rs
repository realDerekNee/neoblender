//! Authoring metadata must follow the evaluated mesh without changing native geometry.
use neoblender_dsl::SceneSession;
use neoblender_ir::{BooleanOperation, Scene, TriMesh, Vec3};
use neoblender_kernel::{csg_boolean, CsgOp};

const PLATE: &str = r#"
plate = box(0.16,0.09,0.008) | cut(cyl(0.004,0.02,segs=32), at=[(-0.065,-0.03,0),(-0.065,0.03,0),(0.065,-0.03,0),(0.065,0.03,0)]) | ground()
plate = plate | mat("titanium")
"#;

fn replay(scene: &Scene, id: &str) -> TriMesh {
    let s = &scene.editable_booleans[id];
    let mut mesh = s.base.clone();
    for step in &s.steps {
        let op = match step.operation {
            BooleanOperation::Difference => CsgOp::Difference,
            BooleanOperation::Union => CsgOp::Union,
            BooleanOperation::Intersect => CsgOp::Intersect,
        };
        for p in &step.offsets {
            let tool = step
                .tool
                .transformed(&neoblender_ir::Mat4::from_translation(Vec3::from_array(*p)));
            mesh = csg_boolean(&mesh, &tool, op);
        }
    }
    mesh
}

#[test]
fn local_operands_survive_placement_pivot_transforms_and_ir_roundtrip() {
    let mut session = SceneSession::new();
    session.eval_script(PLATE, true).unwrap();
    session
        .eval_script("plate = plate | move(1,2,3) | rot(0,0,90) | scale(2,3,2)", false)
        .unwrap();
    let encoded = serde_json::to_string(&session.scene).unwrap();
    let scene: Scene = serde_json::from_str(&encoded).unwrap();
    let recipe = &scene.editable_booleans["plate"];
    assert_eq!(recipe.steps.len(), 1);
    let step = &recipe.steps[0];
    assert_eq!(step.offsets.len(), 4);
    assert!((Vec3::from_array(step.offsets[0]) - Vec3::new(0.06, -0.195, 0.0)).length() < 1e-10);
    assert!((step.tool.aabb().center() - Vec3::new(0., 0., 0.008)).length() < 1e-10);
    let mesh = replay(&scene, "plate");
    let expected = &scene.meshes["mesh_plate"];
    assert!((mesh.signed_volume() - expected.signed_volume()).abs() < 1e-9);
    assert_eq!(mesh.topology_stats().genus, 4);
    assert!((mesh.aabb().min - expected.aabb().min).length() < 1e-10);
}

#[test]
fn stack_invalidated_on_topology_edits_replacement_and_deletion() {
    let mut s = SceneSession::new();
    s.eval_script(PLATE, true).unwrap();
    s.snapshot("before");
    for change in [
        "plate = plate | bevel(0.0002)",
        "plate = cube(1)",
        "delete(plate)",
        "plate = plate | array_linear(2,offset=(0.5,0,0))",
    ] {
        s.eval_script(change, false).unwrap();
        assert!(s.scene.editable_booleans.is_empty(), "{change}");
        s.rollback("before").unwrap();
        assert_eq!(s.scene.editable_booleans.len(), 1);
    }
    assert!(s.eval_script("delete(plate)\nbad = cbu(0.5)", false).is_err());
    assert_eq!(s.scene.editable_booleans.len(), 1);
    s.eval_script("replacement = cube(1)", true).unwrap();
    assert!(s.scene.editable_booleans.is_empty());
}

#[test]
fn opt_out_changes_no_render_data_and_legacy_ir_decodes() {
    let mut s = SceneSession::new();
    s.eval_script(PLATE, true).unwrap();
    let mut enabled = serde_json::to_value(&s.scene).unwrap();
    enabled.as_object_mut().unwrap().remove("editable_booleans").unwrap();
    let plain = PLATE.replace("at=[", "editable=false, at=[");
    s.eval_script(&plain, true).unwrap();
    assert_eq!(enabled, serde_json::to_value(&s.scene).unwrap());
    let legacy: Scene = serde_json::from_value(enabled).unwrap();
    assert!(legacy.editable_booleans.is_empty());
}

#[test]
fn mixed_steps_keep_order_and_single_tool_pivot() {
    let mut s = SceneSession::new();
    s.eval_script(
        "a = cube(1) | union(cube(0.5) | move(0.5,0,0)) | intersect(box(1,2,2)) | cut(cyl(0.2,2))",
        true,
    )
    .unwrap();
    let steps = &s.scene.editable_booleans["a"].steps;
    assert_eq!(steps.len(), 3);
    assert!(matches!(steps[0].operation, BooleanOperation::Union));
    assert!(matches!(steps[1].operation, BooleanOperation::Intersect));
    assert!(matches!(steps[2].operation, BooleanOperation::Difference));
    assert_eq!(steps[2].offsets, [[0.; 3]]);
}

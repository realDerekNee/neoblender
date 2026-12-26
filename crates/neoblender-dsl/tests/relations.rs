//! Relative position, flat support, articulation and per-frame connection checks.
use neoblender_dsl::{require_expect, SceneSession};
use neoblender_ir::{ExpectKind, ExpectReport};
use neoblender_kernel::evaluate_frame;

fn eval(src: &str) -> SceneSession {
    let mut s = SceneSession::new();
    s.eval_script(src, true).unwrap_or_else(|e| panic!("{e}\n{src}"));
    s
}

fn report(src: &str) -> ExpectReport {
    eval(src).verify_expectations(None).unwrap()
}

#[test]
fn signed_offsets_follow_a_moved_building() {
    let script = r#"
        block = empty(pos=(8,14,2))
        threshold = box(2,1,.2) | parent(block)
        desk = box(2,1,.6) | move(0,4,.4) | parent(block)
        expect("offset", desk, threshold, axis="y", min=3.8)
        expect("offset", threshold, desk, axis="y", max=-3.8)
        expect("offset", desk, threshold, axis="z", anchor="top", reference="top", min=.58, max=.62)
        expect("offset", desk, threshold, axis="z", anchor="bottom", reference="top", max=.02)
    "#;
    for src in [script.to_string(), script.replace("(8,14,2)", "(-3,2,7)")] {
        let r = report(&src);
        assert_eq!(r.passed, 4, "{}", r.to_full_text());
    }
    let r = report(&script.replace("0,4,.4", "0,1,.4"));
    assert_eq!(r.failed, 2);
    assert_eq!(r.results[0].measured["offset"], 1.);
    assert!(r.results[0].hint.as_ref().unwrap().contains("+y"));
}

#[test]
fn offset_requires_every_member_and_a_real_reference() {
    let r = report(
        r#"
        floor = cube(1)
        seat1 = cube(.2) | move(0,0,1)
        seat2 = cube(.2) | move(1,0,2)
        expect("offset", "seat*", floor, axis="z", max=1.5)
        expect("offset", "seat*", "missing*", axis="y", min=0)
    "#,
    );
    assert_eq!(r.failed, 2);
    let item = &r.results[0];
    assert_eq!((item.checked, item.failed), (2, 1));
    assert_eq!(item.worst, ["seat2", "floor"]);
    assert!(r.results[1].observed.contains("no visible object"));
}

#[test]
fn flat_support_checks_height_footprint_and_actual_contact() {
    let r = report(
        r#"
        base = box(2,2,1)
        load = box(1,1,1) | move(0,0,1)
        floating = box(1,1,1) | move(0,0,1.04)
        side = box(1,1,1) | move(1.5,0,0)
        inside = box(.2,.2,.2)
        edge = box(1,1,1) | move(1.5,0,1)
        expect("supported", load, base)
        expect("supported", floating, base)
        expect("supported", base, load)
        expect("supported", side, base)
        expect("supported", inside, base)
        expect("supported", edge, base)
    "#,
    );
    assert!(r.results[0].pass, "{}", r.to_full_text());
    assert_eq!(r.failed, 5);
    assert!((r.results[1].measured["vertical_gap"] - 0.04).abs() < 1e-6);
    assert!(r.results[3].observed.contains("footprint"));
}

#[test]
fn an_empty_hole_does_not_support_a_load_even_at_the_right_height() {
    let r = report(
        r#"
        ring = torus(2,.2,segs=32,minor_segs=12)
        bead = sphere(.1) | move(0,0,.3)
        expect("supported", bead, ring, tol=.002)
    "#,
    );
    assert_eq!(r.failed, 1, "{}", r.to_full_text());
    let m = &r.results[0].measured;
    assert!(m["vertical_gap"].abs() < 0.002);
    assert!(m["distance"] > 1.);
}

#[test]
fn a_fitted_joint_can_overlap_while_a_touch_check_rejects_it() {
    let r = report(
        r#"
        housing = box(2,2,2)
        bearing = box(.2,.2,.2)
        bar = box(3,.2,.2)
        expect("connected", bearing, housing)
        expect("connected", bar, housing)
        expect("touch", bearing, housing)
        expect("touch", bar, housing)
    "#,
    );
    assert!(r.results[0].pass && r.results[1].pass, "{}", r.to_full_text());
    assert_eq!(r.failed, 2);
}

#[test]
fn a_joint_can_detach_between_valid_keys() {
    let src = r#"
        timeline(fps=24,frames=4)
        base = box(3,3,1)
        load = box(1,1,1) | ground()
        anim(load,0..2,from_pos=(0,0,.5),to_pos=(0,0,.62),ease="linear")
        anim(load,2..4,from_pos=(0,0,.62),to_pos=(0,0,.5),ease="linear")
        expect("connected", load, base, frame=0, through=4, tol=.08)
    "#;
    let s = eval(src);
    let r = s.verify_expectations(None).unwrap();
    assert_eq!((r.total, r.failed), (5, 1), "{}", r.to_full_text());
    assert!(!r.results[2].pass && r.results[2].frame == 2.);
    assert!((r.results[2].measured["distance"] - 0.12).abs() < 1e-6);
    assert!(require_expect(Some(&r)).unwrap_err().contains("[frame 2]"));
    let pose = evaluate_frame(&s.scene, 4.);
    assert_eq!(s.verify_at(&pose).unwrap().to_full_text(), r.to_full_text());
    let good = report(&src.replace(".62", ".505"));
    assert!(require_expect(Some(&good)).is_ok());
}

#[test]
fn attachment_order_on_moving_hidden_pivots_is_checked_each_frame() {
    let src = r#"
        timeline(fps=24,frames=4)
        rig=empty(pos=(0,2,3))
        upper=empty(pos=(0,0,1),parent=rig)
        lower=empty(pos=(0,0,.5),parent=rig)
        anim(upper,0..4,from_pos=(0,0,1),to_pos=(0,0,0),ease="linear")
        expect("offset",upper,lower,axis="z",anchor="origin",reference="origin",min=.01,frame=0,through=4)
    "#;
    let r = report(src);
    assert_eq!(r.failed, 3, "{}", r.to_full_text());
    assert_eq!(r.results[2].measured["offset"], 0.);
    assert!(report(&src.replace("to_pos=(0,0,0)", "to_pos=(0,0,.6)")).all_passed());
}

#[test]
fn articulation_uses_line_segment_in_the_declared_plane() {
    let src = r#"
        timeline(fps=24,frames=4)
        axle = empty(pos=(3,-1,0))
        center = sphere(.1) | move(0,0,.25) | parent(axle)
        joint = sphere(.04) | move(0,.5,0) | parent(axle)
        tip = sphere(.08) | move(0,2,0) | parent(axle)
        anim(axle,0..4,from_rot=(0,0,0),to_rot=(0,0,150),ease="linear")
        expect("straight",center,joint,tip,plane="xy",tol=.003,frame=0,through=4)
    "#;
    let good = report(src);
    assert_eq!(good.passed, 5, "{}", good.to_full_text());
    assert_eq!(good.results[2].kind, ExpectKind::Straight);
    assert_eq!(good.results[2].subjects, ["center", "joint", "tip"]);
    assert!((good.results[2].measured["t"] - 0.25).abs() < 0.001);
    assert_eq!(report(&src.replace("0,.5,0", ".04,.5,0")).failed, 5);
    assert_eq!(report(&src.replace("0,.5,0", "0,3,0")).failed, 5);
    assert_eq!(report(&src.replace("plane=\"xy\",", "")).failed, 5);
}

#[test]
fn invalid_ranges_and_ambiguous_relations_are_errors() {
    for line in [
        r#"expect("touch",a,b,through=1)"#,
        r#"expect("connected",a,b,frame=0,through=256)"#,
        r#"expect("gap",a,b,min=0,frame=3,through=2)"#,
        r#"expect("supported",a,b,frame=.5,through=1)"#,
        r#"expect("pos",a,x=0,frame=0,through=1)"#,
        r#"expect("offset",a,b,axis="z")"#,
        r#"expect("offset",a,b,axis="p",min=0)"#,
        r#"expect("offset",a,b,axis="y",min=3,max=-3)"#,
        r#"expect("offset",a,b,axis="y",reference="oops",min=0)"#,
        r#"expect("straight",a,a,b)"#,
        r#"expect("straight",a,"b*",c)"#,
        r#"expect("straight",a,b,c,plane="xzq")"#,
    ] {
        let src = format!("a=cube(1)\nb=cube(1)\nc=cube(1)\n{line}");
        assert!(SceneSession::new().eval_script(&src, true).is_err(), "{line}");
    }
}

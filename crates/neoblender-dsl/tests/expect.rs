//! `expect(...)`: declared checks recorded during evaluation and verified after the whole script is built.

use neoblender_dsl::SceneSession;
use neoblender_ir::{ExpectReport, ExpectResult};

fn eval(src: &str) -> SceneSession {
    let mut s = SceneSession::new();
    s.eval_script(src, true).unwrap_or_else(|e| panic!("{e}\n{src}"));
    s
}

fn report(src: &str) -> ExpectReport {
    eval(src)
        .verify_expectations(None)
        .expect("the script declares expectations")
}

/// The single result of a script with one `expect(...)` line.
fn one(src: &str) -> ExpectResult {
    let r = report(src);
    assert_eq!(r.results.len(), 1, "{}", r.to_full_text());
    r.results.into_iter().next().unwrap()
}

fn err(src: &str) -> String {
    SceneSession::new().eval_script(src, true).unwrap_err()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

const STACK: &str = "a = box(1,1,1) | ground()\nb = box(0.5,0.5,0.5) | on(a)\n";

#[test]
fn touch_passes_on_contact_and_reports_the_gap_otherwise() {
    let r = one(&format!("{STACK}expect(\"touch\", b, a)"));
    assert!(r.pass && r.observed == "touching" && r.checked == 1, "{r:?}");

    let r = one("a = box(1,1,1) | ground()\nc = box(0.5,0.5,0.5) | move(0,0,1.3)\nexpect(\"touch\", c, a)");
    assert!(!r.pass);
    assert!(close(r.measured["distance"], 0.05), "{r:?}");
    assert_eq!(r.observed, "50.00 mm apart");
    assert_eq!(r.want, "touch within 0.10 mm");
    assert!(r.hint.as_deref().unwrap().starts_with("closest points"), "{r:?}");
    assert!(
        r.to_compact_text().starts_with(
            "EXPECT FAIL[c~a] L3 touch: 50.00 mm apart (want touch within 0.10 mm) | hint: closest points"
        ),
        "{}",
        r.to_compact_text()
    );
    // A larger tolerance accepts the same gap.
    assert!(
        one("a = box(1,1,1) | ground()\nc = box(0.5,0.5,0.5) | move(0,0,1.3)\nexpect(\"touch\", c, a, tol=0.06)").pass
    );
}

#[test]
fn touch_fails_on_overlap_and_on_a_part_passing_through() {
    let r = one("a = box(1,1,1) | ground()\nd = box(0.5,0.5,0.5) | move(0,0,1.2)\nexpect(\"touch\", d, a)");
    assert!(!r.pass);
    assert!(close(r.measured["depth"], 0.05), "{r:?}");
    assert_eq!(r.observed, "overlapping, 50.00 mm deep");
    // No vertex of either part is inside the other: the leg goes through the top.
    let r = one(
        "top = box(1.2, 0.8, 0.05) | move(0, 0, 0.725)\nleg = box(0.06, 0.06, 0.7) | move(0.5, 0.3, 0.7)\nexpect(\"touch\", leg, top)",
    );
    assert!(!r.pass && r.observed.contains("passes through"), "{r:?}");
    // A leg standing on the floor under the top touches it.
    assert!(one("top = box(1.2, 0.8, 0.05) | move(0, 0, 0.725)\nleg = box(0.06, 0.06, 0.7) | move(0.5, 0.3, 0.35)\nexpect(\"touch\", leg, top)").pass);
}

#[test]
fn gap_and_apart() {
    let two = "a = box(1,1,1)\nb = box(1,1,1) | move(2,0,0)\n";
    let r = one(&format!("{two}expect(\"gap\", a, b, min=0.5, max=1.5)"));
    assert!(r.pass && close(r.measured["gap"], 1.0), "{r:?}");
    let r = one(&format!("{two}expect(\"gap\", a, b, min=1.2)"));
    assert!(!r.pass);
    assert_eq!(r.observed, "gap 1.0000 m");
    assert_eq!(r.want, "gap >= 1.2000 m +- 0.10 mm");
    assert!(one(&format!("{two}expect(\"gap\", a, b, max=0.9)"))
        .to_compact_text()
        .contains("(want gap 0.00 mm..0.9000 m"));
    assert!(one(&format!("{two}expect(\"apart\", a, b)")).pass);
    // Touching is not apart; an overlap passes a gap only when min allows it.
    let r = one(&format!("{STACK}expect(\"apart\", a, b)"));
    assert!(!r.pass && r.observed == "touching", "{r:?}");
    let press = "a = box(1,1,1) | ground()\nd = box(0.5,0.5,0.5) | move(0,0,1.2)\n";
    assert!(!one(&format!("{press}expect(\"gap\", d, a, max=0.01)")).pass);
    let r = one(&format!("{press}expect(\"gap\", d, a, min=-0.06, max=0)"));
    assert!(r.pass && close(r.measured["gap"], -0.05), "{r:?}");
    for (src, needle) in [
        (format!("{two}expect(\"gap\", a, b)"), "needs min= and/or max="),
        (
            format!("{two}expect(\"gap\", a, b, min=2, max=1)"),
            "min (2) is greater than max (1)",
        ),
        (format!("{two}expect(\"touch\", a, a)"), "needs two different objects"),
    ] {
        let e = err(&src);
        assert!(e.contains(needle), "{e}");
    }
}

#[test]
fn inside_a_solid_a_cavity_and_sticking_out() {
    let r = one("big = box(4,4,4)\nsmall = box(1,1,1) | move(0.5,0,0)\nexpect(\"inside\", small, big)");
    assert!(r.pass && r.observed.starts_with("inside big's solid"), "{r:?}");
    let cup = "cup = box(1,1,1) | shell(0.05, open=\"top\") | ground()\n";
    let r = one(&format!(
        "{cup}ball = sphere(0.2) | move(0,0,0.5)\nexpect(\"inside\", ball, cup)"
    ));
    assert!(r.pass && r.observed.starts_with("within cup's bounds"), "{r:?}");
    let r = one(&format!(
        "{cup}ball = sphere(0.2) | move(0,0,1.0)\nexpect(\"inside\", ball, cup)"
    ));
    assert!(!r.pass && r.observed.contains("on +z"), "{r:?}");
    assert!(r.measured["outside"] > 0.1, "{r:?}");
}

#[test]
fn size_and_pos() {
    let p = "p = box(1.2, 0.72, 0.14) | ground() | move(1, 2, 0)\n";
    let r = one(&format!("{p}expect(\"size\", p, x=1.2, y=0.72, z=0.14)"));
    assert!(r.pass, "{r:?}");
    assert_eq!(r.observed, "size 1.2000 x 0.7200 x 0.1400 m");
    let r = one(&format!("{p}expect(\"size\", p, x=1.0)"));
    assert!(!r.pass && close(r.measured["x"], 1.2), "{r:?}");
    assert_eq!(r.want, "x 1.0000 m +- 0.10 mm");
    assert!(one(&format!("{p}expect(\"size\", p, x=1.0, tol=0.25)")).pass);
    let r = one(&format!("{p}expect(\"pos\", p, x=1, y=2, z=0.07)"));
    assert!(r.pass, "{r:?}");
    assert_eq!(r.observed, "center at (1.0000, 2.0000, 0.0700) m");
    assert_eq!(r.want, "center at x 1.0000 m, y 2.0000 m, z 0.0700 m +- 0.10 mm");
    let r = one(&format!("{p}expect(\"pos\", p, z=0, anchor=\"bottom\")"));
    assert!(r.pass && r.observed.starts_with("bottom at"), "{r:?}");
    let r = one(&format!("{p}expect(\"pos\", p, z=0.2, anchor=\"top\")"));
    assert!(!r.pass && close(r.measured["z"], 0.14), "{r:?}");
    assert!(err(&format!("{p}expect(\"size\", p)")).contains("needs at least one of x=, y=, z="));
    assert!(err(&format!("{p}expect(\"pos\", p, x=1, anchor=\"middle\")")).contains("unknown anchor 'middle'"));
    assert!(err(&format!("{p}expect(\"size\", p, 1.2, 0.7)")).contains("takes 1 positional argument(s)"));
}

#[test]
fn watertight_and_check() {
    // A box without its top face.
    let obj = std::env::temp_dir().join(format!("nb-expect-open-{}.obj", std::process::id()));
    std::fs::write(
        &obj,
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
         f 1 3 2\nf 1 4 3\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n",
    )
    .unwrap();
    let src = format!(
        "a = box(1,1,1) | ground()\ntube = load(\"{}\") | move(3,0,0)\n",
        obj.display()
    );
    assert!(one(&format!("{src}expect(\"watertight\", a)")).pass);
    let r = one(&format!("{src}expect(\"watertight\", tube)"));
    assert!(!r.pass && r.observed.contains("boundary (open) edges"), "{r:?}");
    assert!(r.measured["boundary_edges"] > 0.0);
    assert!(one(&format!("{src}expect(\"check\", a, profile=\"print\")")).pass);
    let r = one(&format!("{src}expect(\"check\", tube, profile=\"print\")"));
    assert!(!r.pass && r.observed.starts_with("ERROR[tube]: open:"), "{r:?}");
    // The whole scene, general profile: open edges are only warnings there.
    let r = one(&format!("{src}expect(\"check\")"));
    assert!(r.pass && r.checked == 2 && r.subjects.is_empty(), "{r:?}");
    assert!(
        r.to_compact_text().starts_with("EXPECT ok[scene] L3 check:"),
        "{}",
        r.to_compact_text()
    );
    assert!(err(&format!("{src}expect(\"check\", a, profile=\"printer\")")).contains("unknown profile 'printer'"));
    let _ = std::fs::remove_file(&obj);
}

#[test]
fn in_frame_with_the_active_or_a_named_camera() {
    let scene = "a = box(1,1,1) | ground()\ncam(\"hero\", frame=\"all\", angle=(40, 28), fill=0.72)\n";
    assert!(one(&format!("{scene}expect(\"in_frame\", a)")).pass);
    // The last cam() is the active one; "hero" is auto-framed although it is not active.
    let close_up = "cam(\"close\", pos=(1.2,-1.2,0.8), target=(0,0,0.5), lens=85)\n";
    let r = one(&format!("{scene}{close_up}expect(\"in_frame\", a)"));
    assert!(!r.pass && r.observed.contains("cut off at the"), "{r:?}");
    assert!(r.hint.is_some() && r.want.contains("camera 'close'"));
    let r = one(&format!("{scene}{close_up}expect(\"in_frame\", a, cam=\"hero\")"));
    assert!(r.pass && r.measured["x_max"] < 1.0, "{r:?}");
    let r = one("a = box(1,1,1) | move(0,0,10)\ncam(\"up\", pos=(0,0,5), target=(0,0,0))\nexpect(\"in_frame\", a)");
    assert!(!r.pass && r.observed.contains("behind camera 'up'"), "{r:?}");
    let e = err(&format!("{scene}expect(\"in_frame\", a, cam=\"heor\")"));
    assert!(e.contains("unknown camera 'heor' (did you mean 'hero'?)"), "{e}");
}

#[test]
fn count_and_material_with_patterns_and_tags() {
    let src =
        "_b = box(0.1,0.1,0.1) | mat(\"gold\")\ninst(_b, at=[(0,0,0),(1,0,0),(2,0,0),(3,0,0)], prefix=\"bolt\")\n\
               floor = plane(8,8) | mat(\"checker\", scale=2)\nhero = sphere(0.3) | move(0,2,1) | tag(\"hero\")\n";
    let r = one(&format!("{src}expect(\"count\", 4, \"bolt_*\")"));
    assert!(
        r.pass && r.observed == "4 objects: bolt_1_0, bolt_1_1, bolt_1_2, bolt_1_3",
        "{r:?}"
    );
    let r = one(&format!("{src}expect(\"count\", 5, \"bolt_*\")"));
    assert!(!r.pass && r.measured["count"] == 4.0 && r.want == "5 visible objects matching 'bolt_*'");
    assert!(one(&format!("{src}expect(\"count\", 1, tag=\"hero\")")).pass);
    assert!(one(&format!("{src}expect(\"count\", 6)")).pass);
    // A count of zero is a fact, not an unknown name.
    assert!(one(&format!("{src}expect(\"count\", 0, \"lid\")")).pass);
    assert!(one(&format!("{src}expect(\"material\", \"bolt_*\", \"gold\")")).pass);
    // A customised preset copy (`checker_1`) still counts as the preset.
    assert!(one(&format!("{src}expect(\"material\", floor, \"checker\")")).pass);
    let r = one(&format!("{src}expect(\"material\", hero, \"chrome\")"));
    assert!(!r.pass && r.observed == "material 'studio_clay'", "{r:?}");
    assert!(err(&format!("{src}expect(\"count\", 1.5)")).contains("whole number"));
}

#[test]
fn patterns_check_every_match_and_report_the_worst() {
    let src = "base = box(4,1,0.2) | ground()\n_p = box(0.2,0.2,0.2)\n\
               inst(_p, at=[(-1,0,0.2),(0,0,0.2),(1,0,0.25)], prefix=\"peg\")\nexpect(\"touch\", \"peg_*\", base)";
    let r = one(src);
    assert!(!r.pass && r.checked == 3 && r.failed == 1, "{r:?}");
    assert_eq!(r.worst, vec!["peg_1_2".to_string(), "base".to_string()]);
    assert!(r.observed.starts_with("peg_1_2~base: 50.00 mm apart"), "{r:?}");
    assert!(r.to_compact_text().contains("; 1 of 3 fail"), "{}", r.to_compact_text());
    let r = one("base = box(4,1,0.2)\nexpect(\"touch\", \"peg_*\", base)");
    assert!(!r.pass && r.observed == "no visible object matches 'peg_*'", "{r:?}");
}

#[test]
fn expectations_name_objects_defined_later_and_typos_are_errors() {
    // Declared first, verified once the whole script is built.
    let r = one("expect(\"touch\", lid, box1)\nbox1 = box(1,1,1) | ground()\nlid = box(1,1,0.1) | on(box1)");
    assert!(r.pass, "{r:?}");
    let mut s = SceneSession::new();
    s.eval_script("flange = box(1,1,0.1)", true).unwrap();
    let before = serde_json::to_value(&s.scene).unwrap();
    let e = s
        .eval_script(
            "bolt = cyl(0.1, 0.3) | on(flange)\nexpect(\"touch\", bolt, flage)",
            false,
        )
        .unwrap_err();
    assert!(
        e.contains("L2: expect(\"touch\"): unknown object 'flage' (did you mean 'flange'?)"),
        "{e}"
    );
    // All or nothing: the failing call added neither the bolt nor the expectation.
    assert_eq!(serde_json::to_value(&s.scene).unwrap(), before);
    assert!(s.expectations().is_empty());
    let e = err("_h = cyl(0.1, 0.3)\nplate = box(1,1,0.1)\nexpect(\"touch\", _h, plate)");
    assert!(e.contains("`_h` is a hidden helper mesh"), "{e}");
}

#[test]
fn unknown_kinds_and_arguments_explain_themselves() {
    let e = err("a = box(1,1,1)\nexpect(\"tuoch\", a, a)");
    assert!(
        e.contains("L2: unknown expect kind 'tuoch' (did you mean 'touch'?); kinds: touch, gap,"),
        "{e}"
    );
    let e = err("a = box(1,1,1)\nb = box(1,1,1) | move(2,0,0)\nexpect(\"touch\", a, b, tolerance=0.1)");
    assert!(e.contains("unknown expect(\"touch\") argument 'tolerance'"), "{e}");
    assert!(e.contains("usage: expect(\"touch\", a, b, tol=)"), "{e}");
    let e = err("a = box(1,1,1)\nexpect(\"touch\", a)");
    assert!(
        e.contains("expect(\"touch\") takes 2 positional argument(s) after the kind, got 1"),
        "{e}"
    );
    assert!(err("expect()").contains("expect needs a kind first"));
    assert!(err("a = box(1,1,1)\nexpct(\"touch\", a, a)").contains("did you mean 'expect'?"));
    assert!(err("a = box(1,1,1)\nexpect(\"size\", a, x=1, tol=-1)").contains("tol must be >= 0"));
}

#[test]
fn units_set_the_default_tolerance_and_the_text() {
    // 0.05 mm passes and 0.2 mm fails the default 0.1 mm, in mm and in m scenes alike.
    for (units, k) in [("mm", 1.0), ("m", 0.001)] {
        let src = format!(
            "units(\"{units}\")\na = box({s},{s},{s}) | ground()\nb = box({s},{s},{s}) | move(0,0,{b})\n\
             p = box({s},{s},{s}) | move({x},0,{h})\nq = box({s},{s},{s}) | move({x},0,{q})\n\
             expect(\"touch\", b, a)\nexpect(\"touch\", q, p)",
            s = 10.0 * k,
            b = 15.05 * k,
            x = 50.0 * k,
            h = 5.0 * k,
            q = 15.2 * k
        );
        let r = report(&src);
        assert!(r.results[0].pass, "{units}: {}", r.to_full_text());
        let fail = &r.results[1];
        assert!(!fail.pass);
        assert_eq!(fail.observed, "0.20 mm apart", "{units}");
        assert_eq!(fail.want, "touch within 0.10 mm", "{units}");
        assert!(close(fail.measured["distance"], 0.2 * k), "{units}: {fail:?}");
    }
    let r = one("units(\"cm\")\na = box(10,10,10) | ground()\nexpect(\"size\", a, z=9)");
    assert_eq!(
        (r.observed.as_str(), r.want.as_str()),
        ("size 10.0000 x 10.0000 x 10.0000 cm", "z 9.0000 cm +- 0.0100 cm")
    );
}

#[test]
fn scripts_without_expect_are_unchanged() {
    // The flange example without its own expect line.
    let src: String = flange_src()
        .lines()
        .filter(|l| !l.starts_with("expect("))
        .map(|l| format!("{l}\n"))
        .collect();
    let plain = eval(&src);
    assert!(plain.verify_expectations(None).is_none() && plain.expectations().is_empty());
    // expect lines only record checks: the scene is byte-identical with them.
    let with = eval(&format!(
        "{src}\nexpect(\"touch\", \"bolt_*\", flange)\nexpect(\"count\", 4, \"bolt_*\")"
    ));
    assert_eq!(
        serde_json::to_string(&plain.scene).unwrap(),
        serde_json::to_string(&with.scene).unwrap()
    );
}

fn flange_src() -> String {
    std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/01_precision_flange.nb"),
    )
    .unwrap()
}

/// The precision flange (examples/01) seats its bolts: hex heads wider than the holes rest on the flange, and the
/// scene's own expect("touch") passes. Its earlier bolts had hex heads narrower than the holes and hung over them,
/// about 4.3 mm from the flange: lint was clean, a declared touch caught it.
#[test]
fn flange_bolts_touch_and_the_old_floating_ones_are_caught() {
    let src = flange_src();
    let shipped = eval(&src).verify_expectations(None).unwrap();
    assert!(shipped.all_passed(), "{}", shipped.to_full_text());
    let seated = &shipped.results[0];
    assert!(seated.checked == 4 && seated.measured["distance"] < 1e-9, "{seated:?}");

    let (start, end) = (
        src.find("# Hex head").unwrap(),
        src.find("expect(\"touch\", \"bolt_*\", flange)\n").unwrap(),
    );
    let old = format!(
        "{}_bolt = prism(6, 0.055, 0.05) | bevel(0.008, sel=\"top_rim\", segs=1) | mat(\"gold\")\n\
         inst(_bolt, at=[(-0.42,-0.20,0.14), (-0.42,0.20,0.14), (0.42,-0.20,0.14), (0.42,0.20,0.14)], prefix=\"bolt\")\n{}",
        &src[..start],
        &src[end + "expect(\"touch\", \"bolt_*\", flange)\n".len()..]
    );
    let mut s = eval(&old);
    assert!(s.lint(true, 16.0 / 9.0).is_clean(), "lint does not see it");
    s.eval_script(
        "expect(\"touch\", \"bolt_*\", flange)\nexpect(\"touch\", collar, flange)\nexpect(\"count\", 4, \"bolt_*\")\n\
         expect(\"size\", flange, x=1.2, y=0.72, z=0.14)\nexpect(\"in_frame\", flange)",
        false,
    )
    .unwrap();
    let r = s.verify_expectations(None).unwrap();
    assert_eq!((r.total, r.passed, r.failed), (5, 4, 1), "{}", r.to_full_text());
    let bolts = &r.results[0];
    assert!(!bolts.pass && bolts.checked == 4 && bolts.failed == 4, "{bolts:?}");
    let gap = bolts.measured["distance"];
    assert!((0.0042..0.0045).contains(&gap), "bolt gap {gap}");
    let text = r.to_compact_text();
    assert!(
        text.starts_with("EXPECT FAIL[bolt_*~flange] L1 touch: bolt_1_")
            && text.contains(" mm apart (want touch within 0.10 mm); 4 of 4 fail"),
        "{text}"
    );
    assert!(text.ends_with("EXPECT: 1 of 5 failed"), "{text}");
}

#[test]
fn expectations_persist_across_incremental_evals() {
    let mut s = SceneSession::new();
    s.eval_script(&format!("{STACK}expect(\"touch\", b, a)"), true).unwrap();
    // Re-declaring the same check replaces it; a new one is added.
    s.eval_script(
        "expect(\"touch\", b, a)\nc = box(0.2,0.2,0.2) | move(3,0,0)\nexpect(\"apart\", c, a)",
        false,
    )
    .unwrap();
    assert_eq!(s.expectations().len(), 2);
    assert_eq!(s.expectations()[0].line, 1, "the later declaration is kept");
    s.snapshot("two");
    // An edit that breaks an earlier expectation shows up on the next verification.
    s.eval_script("b = b | move(0,0,0.1)", false).unwrap();
    let r = s.verify_expectations(None).unwrap();
    assert_eq!((r.passed, r.failed), (1, 1), "{}", r.to_full_text());
    // Deleting an object turns its expectation into a failure, not an error.
    s.eval_script("delete(c)", false).unwrap();
    let r = s.verify_expectations(None).unwrap();
    assert_eq!(r.results[1].observed, "no object 'c'");
    s.rollback("two").unwrap();
    assert!(s.verify_expectations(None).unwrap().all_passed());
    s.eval_script("x = cube(1)", true).unwrap();
    assert!(s.verify_expectations(None).is_none(), "a reset clears them");
}

#[test]
fn frame_argument_verifies_at_that_frame() {
    let src = "timeline(fps=30, frames=30)\nb = box(1,1,1) | ground()\nanim(b, 0..30, move=(2,0,0), ease=\"linear\")\n";
    assert!(one(&format!("{src}expect(\"pos\", b, x=0)")).pass);
    let r = one(&format!("{src}expect(\"pos\", b, x=2, frame=30)"));
    assert!(r.pass && r.frame == 30.0, "{r:?}");
    // A caller can move the expectations without their own frame=.
    let s = eval(&format!("{src}expect(\"pos\", b, x=1)"));
    assert!(s.verify_expectations(Some(15.0)).unwrap().all_passed());
    assert!(!s.verify_expectations(None).unwrap().all_passed());
}

/// The architectural pavilion (examples/04, a timing benchmark scene, so the lines are appended here rather than
/// shipped in it): the intent its layout implies holds.
#[test]
fn pavilion_intent_holds() {
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/04_architectural_pavilion.nb"),
    )
    .unwrap();
    let r = report(&format!(
        "{src}\nexpect(\"touch\", \"col_*\", plaza)\nexpect(\"touch\", \"col_*\", roof)\nexpect(\"count\", 8, \"col_*\")\n\
         expect(\"apart\", sculpture, \"col_*\")\nexpect(\"in_frame\", sculpture, frame=60)\n"
    ));
    assert_eq!((r.total, r.passed), (5, 5), "{}", r.to_full_text());
    assert_eq!((r.results[0].checked, r.results[1].checked), (8, 8));
    assert_eq!(r.results[4].frame, 60.0);
    assert_eq!(r.to_compact_text(), "EXPECT: all 5 passed");
}

//! CLI contract consumed by Agents: no stdout chatter, meaningful failures,
//! and actual artifact metadata rather than an optimistic success flag.
use serde_json::Value;
use std::{path::Path, process::Command};

const CLI: &str = env!("CARGO_BIN_EXE_neoblender");
fn run(args: &[&str], should_succeed: bool) -> Value {
    let out = Command::new(CLI).args(args).output().expect("launch CLI");
    assert_eq!(
        out.status.success(),
        should_succeed,
        "{:?}: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    let v: Value = serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|err| panic!("{err}: {}", String::from_utf8_lossy(&out.stdout)));
    assert_eq!(v["schema"], "neoblender-cli-v1");
    assert_eq!(v["ok"], should_succeed);
    v
}
#[test]
fn invalid_arguments_are_actionable_and_machine_readable() {
    let issue = run(&["eval", "--sampls", "4", "--json"], false);
    assert_eq!(issue["error"]["code"], "ARGUMENT");
    assert!(issue["error"]["message"].as_str().unwrap().contains("--samples"));
    assert!(issue["error"]["hint"].as_str().unwrap().contains("--help"));
    assert!(run(&["eval", "--out", "--lint", "--json"], false)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("requires"));
    assert_eq!(
        run(&["eval", "--samples", "zero", "--json"], false)["error"]["code"],
        "ARGUMENT"
    );
    assert!(run(&["eval", "--help", "--json"], true)["help"]
        .as_str()
        .unwrap()
        .contains("--pathtrace"));
}
#[test]
fn dsl_errors_are_distinct_from_cli_flags() {
    let p = std::env::temp_dir().join(format!("nb-dsl-error-{}.nb", std::process::id()));
    for script in ["plate = boxx(1,1,1)", "plate = box("] {
        std::fs::write(&p, script).unwrap();
        let issue = run(&["eval", p.to_str().unwrap(), "--json"], false);
        assert_eq!(issue["error"]["code"], "DSL");
        assert!(issue["error"]["hint"].as_str().unwrap().contains("SKILL.md"));
    }
}
#[test]
fn json_reports_real_geometry_and_artifacts() {
    let d = std::env::temp_dir().join(format!("nb-agent-cli-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let src = d.join("model.nb");
    let dst = d.join("model.glb");
    std::fs::write(
        &src,
        "plate = box(1.2,0.8,0.12) | cut(cyl(0.08,0.4), at=[(-0.3,0,0),(0.3,0,0)]) | bevel(0.01)\n",
    )
    .unwrap();
    let r = run(
        &[
            "eval",
            src.to_str().unwrap(),
            "--lint",
            "--out",
            dst.to_str().unwrap(),
            "--json",
        ],
        true,
    );
    assert_eq!(r["summary"]["objects"]["plate"]["wt"], true);
    assert!(r["lint"]["clean"].is_boolean());
    assert_eq!(r["lint"]["report"]["parts"][0]["stats"]["genus"], 2);
    let a = &r["artifacts"][0];
    assert_eq!(a["kind"], "glb");
    assert_eq!(a["bytes"].as_u64().unwrap(), std::fs::metadata(&dst).unwrap().len());
    assert!(Path::new(a["path"].as_str().unwrap()).is_file());
    let r = run(
        &[
            "eval",
            src.to_str().unwrap(),
            "--out",
            dst.to_str().unwrap(),
            "--out",
            d.join("bad.unsupported").to_str().unwrap(),
            "--json",
        ],
        false,
    );
    assert_eq!(r["artifacts"].as_array().unwrap().len(), 1);
    assert!(
        run(&["inspect", d.join("missing.blend").to_str().unwrap(), "--json"], false)["error"]["message"]
            .as_str()
            .unwrap()
            .contains("does not exist")
    );
    std::fs::remove_dir_all(d).unwrap();
}
#[test]
fn bpy_native_check_is_json() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/05_bpy_compat.py");
    let r = run(&["bpy", src.to_str().unwrap(), "--check-native", "--json"], true);
    assert_eq!(r["bpy_engine"], "native");
    let fail = run(
        &[
            "bpy",
            src.to_str().unwrap(),
            "--native-only",
            "--blender-only",
            "--json",
        ],
        false,
    );
    assert!(fail["error"]["message"]
        .as_str()
        .unwrap()
        .contains("mutually exclusive"));
    assert!(r["native_check"]["objects"].as_u64().unwrap() >= 1);
}

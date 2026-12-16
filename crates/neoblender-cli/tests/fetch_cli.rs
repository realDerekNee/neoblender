//! `neoblender fetch` CLI contract, without the network: refusals are machine-readable errors and leave nothing
//! behind; argument mistakes are ARGUMENT errors.
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

const CLI: &str = env!("CARGO_BIN_EXE_neoblender");

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("nbfetch-cli-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_in(cwd: &Path, args: &[&str]) -> (bool, Value, String) {
    let out = Command::new(CLI)
        .args(args)
        .current_dir(cwd)
        .env("NEOBLENDER_DAEMON", "0")
        .output()
        .expect("launch CLI");
    let v: Value = if args.contains(&"--json") {
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&out.stdout)))
    } else {
        Value::Null
    };
    (
        out.status.success(),
        v,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn refusals_are_fetch_errors_with_a_refusal_code_and_leave_nothing() {
    let cwd = scratch("refuse");
    for (url, kind, refusal) in [
        ("http://dl.polyhaven.org/file/a.hdr", "hdri", "scheme"),
        ("ftp://example.com/a.png", "image", "scheme"),
        ("https://user:secret@example.com/a.png", "image", "userinfo"),
        ("https://127.0.0.1/a.png", "texture", "address_private"),
        ("https://169.254.169.254/latest/meta-data/", "other", "address_private"),
        ("https://[::1]:8443/a.glb", "model", "address_private"),
        ("https://10.0.0.8/a.png", "image", "address_private"),
        ("https://localhost/a.png", "image", "address_private"),
        ("https://127.1/a.png", "image", "url"),
    ] {
        let (ok, v, _) = run_in(&cwd, &["fetch", url, "--kind", kind, "--json"]);
        assert!(!ok, "{url}");
        assert_eq!(v["schema"], "neoblender-cli-v1");
        assert_eq!(v["command"], "fetch");
        assert_eq!(v["ok"], false);
        assert_eq!(v["error"]["code"], "FETCH", "{url}: {v}");
        assert_eq!(v["error"]["details"]["refusal"], refusal, "{url}: {v}");
        assert!(v["error"]["hint"].as_str().unwrap().contains("Nothing was saved"));
        assert_eq!(v["artifacts"].as_array().unwrap().len(), 0);
    }
    // Text mode: one error line with the code, plus the hint.
    let (ok, _, err) = run_in(&cwd, &["fetch", "http://example.com/a.png", "--kind", "image"]);
    assert!(!ok);
    assert!(err.starts_with("error: fetch refused [scheme]: only https://"), "{err}");
    assert!(err.contains("\nHint: Nothing was saved"), "{err}");
    assert!(
        std::fs::read_dir(&cwd).unwrap().next().is_none(),
        "a refused fetch created something in the working directory"
    );
    std::fs::remove_dir_all(&cwd).unwrap();
}

#[test]
fn argument_mistakes_are_argument_errors() {
    let cwd = scratch("args");
    for args in [
        &["fetch", "--json"][..],
        &["fetch", "https://example.com/a.png", "--json"],
        &["fetch", "https://example.com/a.png", "--kind", "exe", "--json"],
        &["fetch", "https://example.com/a.png", "--kind", "--json"],
        &[
            "fetch",
            "https://example.com/a.png",
            "--kind",
            "image",
            "--max-mb",
            "600",
            "--json",
        ],
        &[
            "fetch",
            "https://example.com/a.png",
            "--kind",
            "image",
            "--max-mb",
            "0",
            "--json",
        ],
        &[
            "fetch",
            "https://example.com/a.png",
            "--kind",
            "image",
            "--max-mb",
            "lots",
            "--json",
        ],
        &[
            "fetch",
            "https://example.com/a.png",
            "--kind",
            "image",
            "--out",
            "x",
            "--json",
        ],
        &[
            "fetch",
            "https://example.com/a.png",
            "https://example.com/b.png",
            "--kind",
            "image",
            "--json",
        ],
    ] {
        let (ok, v, _) = run_in(&cwd, args);
        assert!(!ok, "{args:?}");
        assert_eq!(v["error"]["code"], "ARGUMENT", "{args:?}: {v}");
    }
    let (ok, v, _) = run_in(&cwd, &["fetch", "--help", "--json"]);
    assert!(ok);
    assert!(v["help"]
        .as_str()
        .unwrap()
        .contains("neoblender fetch <https-url> --kind"));
    assert!(std::fs::read_dir(&cwd).unwrap().next().is_none());
    std::fs::remove_dir_all(&cwd).unwrap();
}

#[cfg(unix)]
#[test]
fn a_symlinked_download_folder_is_refused() {
    let cwd = scratch("link");
    std::fs::create_dir(cwd.join("elsewhere")).unwrap();
    std::fs::create_dir(cwd.join("assets")).unwrap();
    std::os::unix::fs::symlink(cwd.join("elsewhere"), cwd.join("assets").join("downloads")).unwrap();
    // The default folder ./assets/downloads is a symlink: refused before any network.
    let (ok, v, _) = run_in(
        &cwd,
        &["fetch", "https://dl.example.org/a.png", "--kind", "image", "--json"],
    );
    assert!(!ok);
    assert_eq!(v["error"]["details"]["refusal"], "folder_symlink", "{v}");
    std::fs::remove_dir_all(&cwd).unwrap();
}

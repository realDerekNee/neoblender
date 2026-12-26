//! `neoblender daemon`: commands forwarded to a warm daemon behave exactly like in-process ones, and every
//! obstacle (no daemon, unusable socket directory, another build) silently falls back to in-process.
#![cfg(unix)]
use serde_json::Value;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

const CLI: &str = env!("CARGO_BIN_EXE_neoblender");
const SCENE: &str = "units(\"m\")\nenv(\"studio_softbox\")\nfloor = plane(4, 4) | mat(\"checker\")\npart = box(1, 0.6, 0.3) | bevel(0.03) | ground() | mat(\"brushed_steel\")\ncam(\"hero\", frame=\"all\", angle=(35, 25))\n";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("nbd-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Runs `exe args` in `cwd` with `NEOBLENDER_DAEMON_DIR=dir` plus `env`.
fn cli(exe: &Path, dir: &Path, cwd: &Path, args: &[&str], env: &[(&str, &str)], stdin: Option<&str>) -> Output {
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .current_dir(cwd)
        .env("NEOBLENDER_DAEMON_DIR", dir)
        .env_remove("NEOBLENDER_DAEMON")
        .stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if env.iter().any(|(k, _)| *k == "NB_AGX_LUT") {
        cmd.env_remove("NB_AGX_ANALYTIC").env_remove("HB_AGX_ANALYTIC");
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("launch CLI");
    if let Some(s) = stdin {
        use std::io::Write;
        child.stdin.take().unwrap().write_all(s.as_bytes()).unwrap();
    }
    child.wait_with_output().unwrap()
}

fn status(exe: &Path, dir: &Path) -> Value {
    let out = cli(
        exe,
        dir,
        &std::env::temp_dir(),
        &["daemon", "status", "--json"],
        &[],
        None,
    );
    assert!(out.status.success());
    serde_json::from_slice::<Value>(&out.stdout).unwrap()["daemon"].clone()
}

fn served(exe: &Path, dir: &Path) -> u64 {
    status(exe, dir)["served"].as_u64().unwrap_or(0)
}

/// Stops the daemon even when an assertion fails.
struct Daemon<'a> {
    exe: &'a Path,
    dir: PathBuf,
}
impl<'a> Daemon<'a> {
    fn start(exe: &'a Path, dir: &Path) -> Self {
        Self::start_with_env(exe, dir, &[])
    }
    fn start_with_env(exe: &'a Path, dir: &Path, env: &[(&str, &str)]) -> Self {
        let out = cli(
            exe,
            dir,
            &std::env::temp_dir(),
            &["daemon", "start", "--idle-timeout", "120", "--json"],
            env,
            None,
        );
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["daemon"]["running"], true);
        assert_eq!(v["daemon"]["ready"], true);
        Self {
            exe,
            dir: dir.to_owned(),
        }
    }
}
impl Drop for Daemon<'_> {
    fn drop(&mut self) {
        let _ = cli(
            self.exe,
            &self.dir,
            &std::env::temp_dir(),
            &["daemon", "stop"],
            &[],
            None,
        );
    }
}

/// The JSON report without timings (`ms`, `*_ms`), which naturally differ between runs.
fn untimed(v: &mut Value) {
    match v {
        Value::Object(m) => {
            m.retain(|k, _| !k.ends_with("_ms") && k != "ms");
            m.values_mut().for_each(untimed);
        }
        Value::Array(a) => a.iter_mut().for_each(untimed),
        _ => {}
    }
}

fn json_of(out: &Output) -> Value {
    let mut v: Value =
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&out.stdout)));
    untimed(&mut v);
    v
}

#[test]
fn changed_agx_override_cannot_reuse_a_warm_display_transform() {
    let exe = Path::new(CLI);
    let d = scratch("lut");
    let sock = d.join("s");
    let lut = d.join("grade.cube");
    let set = |rgb: &str| {
        std::fs::write(&lut, format!("LUT_3D_SIZE 2\n{}", format!("{rgb}\n").repeat(8))).unwrap();
    };
    let opts = [
        ("NB_AGX_LUT", lut.to_str().unwrap()),
        ("NB_DISABLE_METAL", "1"),
        ("NB_OIDN_DEVICE", "cpu"),
        ("NB_CACHE_DIR", d.to_str().unwrap()),
        ("NB_DEVICE", "cpu"),
    ];
    set("1 0 0");
    let warm = Daemon::start_with_env(exe, &sock, &opts);
    let draw = || {
        let result = cli(
            exe,
            &sock,
            &d,
            &[
                "eval",
                "-",
                "--pathtrace",
                "test.png",
                "-W",
                "36",
                "-H",
                "24",
                "-s",
                "1",
                "--no-denoise",
                "--device",
                "cpu",
                "--look",
                "agx",
                "--json",
            ],
            &opts,
            Some(SCENE),
        );
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let file = std::fs::read(d.join("test.png")).unwrap();
        let image = neoblender_render::decode_reference(&file).unwrap();
        image.rgba[..3].to_vec()
    };
    assert_eq!(draw(), [255, 0, 0]);
    let count = served(exe, &sock);
    assert!(count > 0, "the first render must use the warmed table");
    std::fs::write(d.join("once.cube"), format!("LUT_3D_SIZE 2\n{}", "0 0 1\n".repeat(8))).unwrap();
    let one = cli(
        exe,
        &sock,
        &d,
        &[
            "eval",
            "-",
            "--pt",
            "one.png",
            "-W",
            "36",
            "-H",
            "24",
            "-s",
            "1",
            "--no-denoise",
            "--device",
            "cpu",
            "--agx-lut",
            "once.cube",
            "--json",
        ],
        &opts,
        Some(SCENE),
    );
    assert!(one.status.success(), "{}", String::from_utf8_lossy(&one.stderr));
    let pic = neoblender_render::decode_reference(&std::fs::read(d.join("one.png")).unwrap()).unwrap();
    assert_eq!(&pic.rgba[..3], &[0, 0, 255]);
    assert_eq!(served(exe, &sock), count);
    assert_eq!(draw(), [255, 0, 0]);
    let count = served(exe, &sock);
    set("0 1 0");
    assert_eq!(draw(), [0, 255, 0]);
    assert_eq!(served(exe, &sock), count);
    drop(warm);
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn forwarded_commands_match_in_process() {
    let exe = Path::new(CLI);
    let dir = scratch("roundtrip");
    let work = dir.join("work");
    std::fs::create_dir_all(work.join("out")).unwrap();
    std::fs::write(work.join("scene.nb"), SCENE).unwrap();
    let daemon = Daemon::start(exe, &dir.join("sock"));
    let sock = daemon.dir.clone();
    let render = [
        "eval",
        "scene.nb",
        "--pathtrace",
        "out/p.png",
        "-W",
        "96",
        "-H",
        "64",
        "-s",
        "4",
        "--json",
    ];

    // Relative paths resolve against the caller's directory; output is byte-identical.
    let before = served(exe, &sock);
    let warm = cli(exe, &sock, &work, &render, &[], None);
    assert!(warm.status.success(), "{}", String::from_utf8_lossy(&warm.stderr));
    assert_eq!(
        served(exe, &sock),
        before + 1,
        "the render did not go through the daemon"
    );
    let warm_png = std::fs::read(work.join("out/p.png")).unwrap();
    std::fs::remove_file(work.join("out/p.png")).unwrap();
    let cold = cli(exe, &sock, &work, &render, &[("NEOBLENDER_DAEMON", "0")], None);
    assert!(cold.status.success());
    assert_eq!(
        served(exe, &sock),
        before + 1,
        "NEOBLENDER_DAEMON=0 must run in-process"
    );
    assert!(
        std::fs::read(work.join("out/p.png")).unwrap() == warm_png,
        "PNG bytes differ"
    );
    assert_eq!(json_of(&warm), json_of(&cold));
    assert_eq!(warm.stderr, cold.stderr);

    // Failures: same status, same JSON error, same stderr.
    for args in [
        &["eval", "missing.nb", "--json"][..],
        &["eval", "scene.nb", "--sampls", "4"][..],
        &["render", "nothing.json", "--json"][..],
    ] {
        let warm = cli(exe, &sock, &work, args, &[], None);
        let cold = cli(exe, &sock, &work, args, &[("NEOBLENDER_DAEMON", "0")], None);
        assert_eq!(warm.status.code(), Some(1), "{args:?}");
        assert_eq!(warm.status.code(), cold.status.code(), "{args:?}");
        assert_eq!(warm.stderr, cold.stderr, "{args:?}");
        if args.contains(&"--json") {
            assert_eq!(json_of(&warm), json_of(&cold), "{args:?}");
        } else {
            assert_eq!(warm.stdout, cold.stdout, "{args:?}");
        }
    }

    // Text output and a script on stdin.
    let text = ["eval", "-", "--out", "out/part.stl"];
    let before = served(exe, &sock);
    let warm = cli(exe, &sock, &work, &text, &[], Some(SCENE));
    assert_eq!(served(exe, &sock), before + 1);
    let cold = cli(exe, &sock, &work, &text, &[("NEOBLENDER_DAEMON", "0")], Some(SCENE));
    assert!(warm.status.success() && cold.status.success());
    let strip = |o: &Output| {
        String::from_utf8_lossy(&o.stdout)
            .lines()
            .filter(|l| !l.starts_with("DONE:") && !l.starts_with("EXPORT"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(strip(&warm), strip(&cold));
    assert!(work.join("out/part.stl").is_file());

    // Settings read once per process (NB_* / HB_*) that differ from the daemon's run in-process.
    let before = status(exe, &sock);
    let mut settings = vec![("NB_DEVICE", "cpu")];
    if std::env::var("NB_DEVICE").as_deref() == Ok("cpu") {
        // CPU-only test hosts already start the daemon on this device.
        // Change a second process setting without enabling a GPU.
        let cache = std::env::var("NB_CPU_BVH_CACHE");
        settings.push(("NB_CPU_BVH_CACHE", if cache.as_deref() == Ok("0") { "1" } else { "0" }));
    }
    let cpu = cli(exe, &sock, &work, &render, &settings, None);
    assert!(cpu.status.success());
    let after = status(exe, &sock);
    assert_eq!(after["served"], before["served"]);
    assert_eq!(json_of(&cpu)["artifacts"][0]["details"]["device"], "cpu");

    // Other commands never go to the daemon.
    let v = cli(exe, &sock, &work, &["--version"], &[], None);
    assert!(v.status.success());
    assert_eq!(served(exe, &sock), after["served"].as_u64().unwrap());

    drop(daemon);
    assert_eq!(status(exe, &sock)["running"], false);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn no_daemon_or_unusable_socket_dir_runs_in_process() {
    let exe = Path::new(CLI);
    let dir = scratch("fallback");
    std::fs::write(dir.join("scene.nb"), SCENE).unwrap();
    let args = ["eval", "scene.nb", "--out", "part.glb", "--json"];

    // No daemon running.
    let out = cli(exe, &dir.join("none"), &dir, &args, &[], None);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.stderr.is_empty());

    // A socket directory others can write to, or a file in its place: never used, never an error.
    let open = dir.join("open");
    std::fs::create_dir_all(&open).unwrap();
    std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o777)).unwrap();
    for sock_dir in [open.clone(), dir.join("scene.nb")] {
        let out = cli(exe, &sock_dir, &dir, &args, &[], None);
        assert!(out.status.success());
        assert!(out.stderr.is_empty());
        assert_eq!(json_of(&out)["ok"], true);
        for mode in ["auto", "1"] {
            let out = cli(exe, &sock_dir, &dir, &args, &[("NEOBLENDER_DAEMON", mode)], None);
            assert!(out.status.success() && out.stderr.is_empty());
        }
    }
    // Starting one there is refused with a reason.
    let out = cli(exe, &open, &dir, &["daemon", "start"], &[], None);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("0700"));

    // A stale socket file nobody listens on.
    let stale = dir.join("stale");
    let out = cli(exe, &stale, &dir, &["daemon", "status"], &[], None);
    assert!(out.status.success());
    std::fs::create_dir_all(&stale).unwrap();
    std::fs::set_permissions(&stale, std::fs::Permissions::from_mode(0o700)).unwrap();
    let d = Daemon::start(exe, &stale);
    let sock = status(exe, &stale)["socket"].as_str().unwrap().to_owned();
    drop(d);
    std::os::unix::net::UnixListener::bind(&sock).map(drop).unwrap();
    let out = cli(exe, &stale, &dir, &args, &[], None);
    assert!(out.status.success() && out.stderr.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A copy of the binary is another build: it neither uses nor stops the original's daemon, and a daemon
/// whose executable changes on disk exits by itself.
#[test]
fn other_builds_do_not_share_a_daemon() {
    let exe = Path::new(CLI);
    let dir = scratch("builds");
    let sock = dir.join("sock");
    let copy = dir.join("neoblender-copy");
    std::fs::copy(exe, &copy).unwrap();
    std::fs::write(dir.join("scene.nb"), SCENE).unwrap();
    let original = Daemon::start(exe, &sock);
    assert_eq!(status(&copy, &sock)["running"], false);
    let before = served(exe, &sock);
    let out = cli(&copy, &sock, &dir, &["eval", "scene.nb", "--json"], &[], None);
    assert!(out.status.success());
    assert_eq!(served(exe, &sock), before, "a different build used the daemon");

    let copied = Daemon::start(&copy, &sock);
    assert_ne!(status(&copy, &sock)["build"], status(exe, &sock)["build"]);
    // "Rebuild" the copy the way cargo does (new file renamed over the old one; Linux refuses to open a
    // running executable for writing with ETXTBSY): its daemon notices and leaves.
    let rebuilt = dir.join("neoblender-copy.new");
    std::fs::copy(exe, &rebuilt).unwrap();
    std::fs::rename(&rebuilt, &copy).unwrap();
    let t = Instant::now();
    let pid = status(exe, &sock)["pid"].as_i64().unwrap();
    loop {
        let alive = std::fs::read_dir(&sock)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "sock"))
            .count();
        if alive == 1 {
            break;
        }
        assert!(
            t.elapsed() < Duration::from_secs(10),
            "the daemon of the replaced binary is still there"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(status(exe, &sock)["pid"].as_i64().unwrap(), pid);
    drop(copied);
    drop(original);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `NEOBLENDER_DAEMON=auto`: the first command runs in-process and leaves a daemon for the next ones.
#[test]
fn auto_mode_starts_a_daemon() {
    let exe = Path::new(CLI);
    let dir = scratch("auto");
    let sock = dir.join("sock");
    std::fs::write(dir.join("scene.nb"), SCENE).unwrap();
    let _guard = Daemon { exe, dir: sock.clone() };
    let env = [("NEOBLENDER_DAEMON", "auto"), ("NEOBLENDER_DAEMON_IDLE", "60")];
    let args = ["eval", "scene.nb", "--json"];
    let first = cli(exe, &sock, &dir, &args, &env, None);
    assert!(first.status.success() && first.stderr.is_empty());
    let t = Instant::now();
    while status(exe, &sock)["ready"] != true {
        assert!(t.elapsed() < Duration::from_secs(60), "no daemon came up");
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(status(exe, &sock)["idle_timeout_s"], 60);
    let second = cli(exe, &sock, &dir, &args, &env, None);
    assert!(second.status.success());
    assert_eq!(served(exe, &sock), 1);
    assert_eq!(json_of(&first), json_of(&second));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Killing the caller (Ctrl-C, a harness timeout) stops its command, as it would in-process: the daemon exits
/// instead of rendering on for nobody.
#[test]
fn caller_hangup_stops_the_command() {
    let exe = Path::new(CLI);
    let dir = scratch("hangup");
    let sock = dir.join("sock");
    std::fs::write(dir.join("scene.nb"), SCENE).unwrap();
    let daemon = Daemon::start(exe, &sock);
    let pid = status(exe, &sock)["pid"].as_i64().unwrap();
    let mut long = Command::new(exe)
        .args([
            "eval",
            "scene.nb",
            "--pathtrace",
            "slow.png",
            "-W",
            "1920",
            "-H",
            "1080",
            "-s",
            "4096",
        ])
        .args(["--device", "cpu"])
        .current_dir(&dir)
        .env("NEOBLENDER_DAEMON_DIR", &sock)
        .env_remove("NEOBLENDER_DAEMON")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t = Instant::now();
    while status(exe, &sock)["busy"] != true {
        assert!(
            t.elapsed() < Duration::from_secs(20),
            "the render never reached the daemon"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    long.kill().unwrap();
    long.wait().unwrap();
    let t = Instant::now();
    while alive(pid) {
        assert!(
            t.elapsed() < Duration::from_secs(5),
            "the daemon kept rendering for a dead caller"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(status(exe, &sock)["running"], false);
    assert!(!dir.join("slow.png").exists());
    drop(daemon);
    let _ = std::fs::remove_dir_all(&dir);
}

fn alive(pid: i64) -> bool {
    Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Callers arriving together: one at a time goes through the daemon, the others wait briefly or run in-process;
/// every one of them gets the same image.
#[test]
fn parallel_callers_get_identical_results() {
    let exe = Path::new(CLI);
    let dir = scratch("parallel");
    let sock = dir.join("sock");
    std::fs::write(dir.join("scene.nb"), SCENE).unwrap();
    let daemon = Daemon::start(exe, &sock);
    let render = |out: &str, env: &[(&str, &str)]| {
        let args = [
            "eval",
            "scene.nb",
            "--pathtrace",
            out,
            "-W",
            "160",
            "-H",
            "120",
            "-s",
            "8",
            "--json",
        ];
        cli(exe, &sock, &dir, &args, env, None)
    };
    assert!(render("ref.png", &[("NEOBLENDER_DAEMON", "0")]).status.success());
    let reference = std::fs::read(dir.join("ref.png")).unwrap();
    let before = served(exe, &sock);
    let outs: Vec<String> = (0..6).map(|i| format!("p{i}.png")).collect();
    std::thread::scope(|s| {
        let handles: Vec<_> = outs.iter().map(|o| s.spawn(|| render(o, &[]))).collect();
        for h in handles {
            let out = h.join().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            assert!(out.stderr.is_empty());
        }
    });
    for o in &outs {
        assert!(std::fs::read(dir.join(o)).unwrap() == reference, "{o} differs");
    }
    assert!(served(exe, &sock) > before);
    drop(daemon);
    let _ = std::fs::remove_dir_all(&dir);
}

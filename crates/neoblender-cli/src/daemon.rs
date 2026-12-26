//! Resident render process: `neoblender daemon start|stop|status|run`.
//!
//! A one-shot `neoblender eval ... --pathtrace` pays GPU start-up on every call (Metal device, kernels and
//! denoiser pipelines; on NVIDIA the CUDA context and OptiX modules). A daemon of the *same build* keeps
//! all of that warm, and ordinary `eval` / `render` commands hand it their invocation:
//!
//! - Transport: a Unix socket `<dir>/<build id>.sock`, where `<dir>` is `neoblender-<uid>` under
//!   `$XDG_RUNTIME_DIR` (Linux) or the per-user temp dir (`NEOBLENDER_DAEMON_DIR` overrides). The directory
//!   must be owned by the user with mode 0700; the socket is 0600 and the daemon checks the peer's uid.
//! - Same code path: the client sends argv, cwd, umask and its whole environment, plus its own
//!   stdin/stdout/stderr descriptors (`SCM_RIGHTS`). The daemon installs them as its fds 0/1/2, switches cwd,
//!   umask and environment to the client's, runs [`crate::run_main`] exactly as `main` does and returns the
//!   exit status. Output goes straight into the caller's terminal, pipe or file; relative paths resolve
//!   against the caller's directory.
//! - One request at a time (cwd, environment and fds are process-wide). A caller that finds the daemon busy
//!   retries for at most the daemon's own start-up cost (capped at 0.5 s), then runs in-process, so nobody
//!   queues behind a long render.
//! - Same pixels: the daemon warms up through `neoblender_render::prepare_resident` (no OIDN GPU assist,
//!   which would change the denoising device) plus one tiny render, and calls `leave_persistent` before
//!   every request. Variables read once per process (`NB_*`, `HB_*`, `OIDN_*`, `METAL_*`, `CUDA_*`, ...)
//!   must equal the daemon's; otherwise the request runs in-process.
//! - Version safety: the build id hashes the package version and the executable's identity (device, inode,
//!   size, mtime), and names the socket; the daemon checks it again per request and exits on its own once
//!   its executable is replaced.
//! - Fallback: no daemon, another build, a socket the sandbox forbids, a sandboxed client talking to an
//!   unsandboxed daemon, busy, mismatched settings or a daemon that dies mid-request: the command silently
//!   runs in-process (a request the daemon lost is re-run from scratch). `NEOBLENDER_DAEMON=0` disables
//!   forwarding; `NEOBLENDER_DAEMON=auto` also starts a daemon in the background when none is running.

/// Commands that run in the daemon when one is available.
const FORWARDED: &[&str] = &["eval", "render"];

/// Hands `args` to a running daemon. `Some(status)` when the daemon ran the command; `None` means run it
/// in-process (never an error).
pub(crate) fn forward(args: &[String]) -> Option<i32> {
    // A command-line table is scoped to this invocation. A resident
    // renderer cannot change the process-wide CPU and GPU display grids.
    if !FORWARDED.contains(&args.get(1)?.as_str()) || args.iter().any(|a| a == "--agx-lut") {
        return None;
    }
    #[cfg(unix)]
    {
        imp::forward(args)
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// `neoblender daemon <start|stop|status|run>`.
pub(crate) fn command(args: &[String]) -> Result<(), String> {
    #[cfg(unix)]
    {
        imp::command(args)
    }
    #[cfg(not(unix))]
    {
        let _ = args;
        Err("neoblender daemon needs Unix domain sockets (macOS / Linux); on this platform every command runs in-process".into())
    }
}

#[cfg(unix)]
mod imp {
    use crate::{json_mode, report_field};
    use serde_json::{json, Value};
    use std::collections::HashMap;
    use std::ffi::OsString;
    use std::io::{BufRead, BufReader, Write};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::os::unix::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    const PROTO: u64 = 1;
    const MAX_FRAME: usize = 16 << 20;
    /// Idle time after which a daemon exits: `daemon start` / `NEOBLENDER_DAEMON=auto`.
    const IDLE_EXPLICIT: u64 = 30 * 60;
    const IDLE_AUTO: u64 = 10 * 60;
    /// Variables read once per process (render settings, library start-up). A request whose values differ from
    /// the daemon's runs in-process, since the warm daemon could not honour them.
    const PROCESS_PREFIXES: &[&str] = &[
        "NB_", "HB_", "OIDN_", "METAL_", "MTL_", "CUDA_", "OPTIX_", "RAYON_", "OMP_", "TBB_", "DYLD_", "LD_",
    ];

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Mode {
        Off,
        On,
        Auto,
    }

    fn mode() -> Mode {
        match std::env::var("NEOBLENDER_DAEMON")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "0" | "off" | "false" | "no" | "never" => Mode::Off,
            "auto" => Mode::Auto,
            _ => Mode::On,
        }
    }

    // ---------------------------------------------------------------------------------------------
    // identity and locations
    // ---------------------------------------------------------------------------------------------

    fn fnv(h: &mut u64, bytes: &[u8]) {
        for &b in bytes {
            *h = (*h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }

    /// Build id of the executable at `exe`: package version + file identity. A rebuilt or replaced binary
    /// gets a new id, so it never talks to a daemon of another build.
    fn build_id_of(exe: &Path) -> Option<String> {
        let m = std::fs::metadata(exe).ok()?;
        let mut h = 0xcbf29ce484222325u64;
        fnv(&mut h, env!("CARGO_PKG_VERSION").as_bytes());
        for v in [m.dev(), m.ino(), m.size(), m.mtime() as u64, m.mtime_nsec() as u64] {
            fnv(&mut h, &v.to_le_bytes());
        }
        Some(format!("{h:016x}"))
    }

    fn own_exe() -> Option<PathBuf> {
        let exe = std::env::current_exe().ok()?;
        Some(std::fs::canonicalize(&exe).unwrap_or(exe))
    }

    fn uid() -> u32 {
        unsafe { libc::geteuid() }
    }

    /// Socket directory: `$NEOBLENDER_DAEMON_DIR`, else `neoblender-<uid>` under `$XDG_RUNTIME_DIR` (Linux) or
    /// the per-user temp dir.
    fn runtime_dir() -> PathBuf {
        if let Some(d) = std::env::var_os("NEOBLENDER_DAEMON_DIR").filter(|d| !d.is_empty()) {
            // Absolute, so the daemon (working directory /) and callers anywhere agree on it.
            return std::path::absolute(&d).unwrap_or_else(|_| PathBuf::from(d));
        }
        let name = format!("neoblender-{}", uid());
        let base = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute() && cfg!(not(target_os = "macos")))
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(&name);
        // sun_path holds 104 (macOS) / 108 (Linux) bytes including the NUL; `<16 hex>.sock` adds 22.
        if dir.as_os_str().len() + 22 < 100 {
            dir
        } else {
            PathBuf::from("/tmp").join(name)
        }
    }

    struct Paths {
        dir: PathBuf,
        sock: PathBuf,
        lock: PathBuf,
        log: PathBuf,
    }

    impl Paths {
        fn new(dir: PathBuf, id: &str) -> Self {
            Self {
                sock: dir.join(format!("{id}.sock")),
                lock: dir.join(format!("{id}.lock")),
                log: dir.join(format!("{id}.log")),
                dir,
            }
        }
    }

    /// The socket directory must be a real directory owned by this user and closed to everyone else; with
    /// `create`, a missing one is made with mode 0700.
    fn secure_dir(dir: &Path, create: bool) -> Result<(), String> {
        let meta = match std::fs::symlink_metadata(dir) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && create => {
                std::fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(dir)
                    .map_err(|e| format!("create {}: {e}", dir.display()))?;
                std::fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?
            }
            r => r.map_err(|e| format!("{}: {e}", dir.display()))?,
        };
        if !meta.file_type().is_dir() {
            return Err(format!("{} is not a directory", dir.display()));
        }
        if meta.uid() != uid() || meta.permissions().mode() & 0o077 != 0 {
            return Err(format!(
                "{} must be owned by uid {} with mode 0700 (found uid {}, mode {:o})",
                dir.display(),
                uid(),
                meta.uid(),
                meta.permissions().mode() & 0o777
            ));
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------------
    // framing: [u32 little-endian length][JSON], descriptors in SCM_RIGHTS; replies are JSON lines
    // ---------------------------------------------------------------------------------------------

    fn send_frame(sock: &UnixStream, payload: &[u8], fds: &[RawFd]) -> std::io::Result<()> {
        let mut frame = Vec::with_capacity(4 + payload.len());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(payload);
        let mut sent = 0;
        if !fds.is_empty() {
            unsafe {
                let bytes = std::mem::size_of_val(fds) as u32;
                let space = libc::CMSG_SPACE(bytes) as usize;
                let mut control = vec![0u64; space.div_ceil(8)];
                let mut iov = libc::iovec {
                    iov_base: frame.as_ptr() as *mut libc::c_void,
                    iov_len: frame.len(),
                };
                let mut msg: libc::msghdr = std::mem::zeroed();
                msg.msg_iov = &mut iov;
                msg.msg_iovlen = 1;
                msg.msg_control = control.as_mut_ptr() as *mut libc::c_void;
                msg.msg_controllen = space as _;
                let c = libc::CMSG_FIRSTHDR(&msg);
                (*c).cmsg_level = libc::SOL_SOCKET;
                (*c).cmsg_type = libc::SCM_RIGHTS;
                (*c).cmsg_len = libc::CMSG_LEN(bytes) as _;
                std::ptr::copy_nonoverlapping(fds.as_ptr(), libc::CMSG_DATA(c) as *mut RawFd, fds.len());
                let n = loop {
                    let n = libc::sendmsg(sock.as_raw_fd(), &msg, 0);
                    if n >= 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                        break n;
                    }
                };
                if n < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                sent = n as usize;
            }
        }
        (&*sock).write_all(&frame[sent..])
    }

    fn recv_some(sock: &UnixStream, buf: &mut [u8], fds: &mut Vec<OwnedFd>) -> std::io::Result<usize> {
        unsafe {
            let mut control = [0u64; 32];
            let mut iov = libc::iovec {
                iov_base: buf.as_mut_ptr() as *mut libc::c_void,
                iov_len: buf.len(),
            };
            let mut msg: libc::msghdr = std::mem::zeroed();
            msg.msg_iov = &mut iov;
            msg.msg_iovlen = 1;
            msg.msg_control = control.as_mut_ptr() as *mut libc::c_void;
            msg.msg_controllen = std::mem::size_of_val(&control) as _;
            #[cfg(any(target_os = "linux", target_os = "android"))]
            let flags = libc::MSG_CMSG_CLOEXEC;
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            let flags = 0;
            let n = loop {
                let n = libc::recvmsg(sock.as_raw_fd(), &mut msg, flags);
                if n >= 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                    break n;
                }
            };
            if n < 0 {
                return Err(std::io::Error::last_os_error());
            }
            let mut c = libc::CMSG_FIRSTHDR(&msg);
            while !c.is_null() {
                if (*c).cmsg_level == libc::SOL_SOCKET && (*c).cmsg_type == libc::SCM_RIGHTS {
                    let data = libc::CMSG_DATA(c);
                    let len = (*c).cmsg_len as usize - (data as usize - c as usize);
                    for i in 0..len / std::mem::size_of::<RawFd>() {
                        let fd = std::ptr::read_unaligned((data as *const RawFd).add(i));
                        libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
                        fds.push(OwnedFd::from_raw_fd(fd));
                    }
                }
                c = libc::CMSG_NXTHDR(&msg, c);
            }
            if msg.msg_flags & libc::MSG_CTRUNC != 0 {
                return Err(std::io::Error::other("descriptor message truncated"));
            }
            Ok(n as usize)
        }
    }

    fn recv_frame(sock: &UnixStream) -> std::io::Result<(Value, Vec<OwnedFd>)> {
        let mut data = Vec::new();
        let mut fds = Vec::new();
        let mut buf = vec![0u8; 64 << 10];
        loop {
            if data.len() >= 4 {
                let n = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
                if n > MAX_FRAME {
                    return Err(std::io::Error::other("request too large"));
                }
                if data.len() >= 4 + n {
                    let v = serde_json::from_slice(&data[4..4 + n]).map_err(std::io::Error::other)?;
                    return Ok((v, fds));
                }
            }
            let got = recv_some(sock, &mut buf, &mut fds)?;
            if got == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            data.extend_from_slice(&buf[..got]);
        }
    }

    fn reply(sock: &UnixStream, v: Value) -> std::io::Result<()> {
        let mut line = v.to_string();
        line.push('\n');
        (&*sock).write_all(line.as_bytes())
    }

    /// One control request (`status`, `stop`) to the daemon at `paths`; `None` when none answers.
    fn control(paths: &Paths, id: &str, op: &str) -> Option<Value> {
        let sock = UnixStream::connect(&paths.sock).ok()?;
        sock.set_read_timeout(Some(Duration::from_secs(10))).ok()?;
        let req = json!({"proto": PROTO, "op": op, "build": id});
        send_frame(&sock, req.to_string().as_bytes(), &[]).ok()?;
        let mut line = String::new();
        BufReader::new(&sock).read_line(&mut line).ok()?;
        serde_json::from_str(&line).ok()
    }

    // ---------------------------------------------------------------------------------------------
    // client
    // ---------------------------------------------------------------------------------------------

    enum Outcome {
        /// The daemon ran the command and returned its exit status.
        Done(i32),
        /// No daemon (or it went away before running anything).
        Absent,
        /// The daemon is running another command; worth retrying for this long (its own start-up cost).
        Busy(Duration),
        /// A daemon answered but will not take the request (other settings, sandbox, ...).
        Declined,
    }

    pub(super) fn forward(args: &[String]) -> Option<i32> {
        let mode = mode();
        if mode == Mode::Off {
            return None;
        }
        let t = Instant::now();
        let exe = own_exe()?;
        let id = build_id_of(&exe)?;
        let paths = Paths::new(runtime_dir(), &id);
        let mut outcome = Outcome::Absent;
        if secure_dir(&paths.dir, false).is_ok() {
            let payload = payload(&id, args)?;
            outcome = send_request(&paths, &payload);
            // Waiting for the daemon beats starting cold only while the wait is shorter than a cold start.
            while let Outcome::Busy(worth) = outcome {
                if t.elapsed() >= worth {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(3));
                outcome = send_request(&paths, &payload);
            }
        }
        match outcome {
            Outcome::Done(code) => Some(code),
            Outcome::Absent => {
                if mode == Mode::Auto {
                    let _ = spawn_daemon(&exe, &paths, idle_from_env(IDLE_AUTO));
                }
                None
            }
            Outcome::Busy(_) | Outcome::Declined => None,
        }
    }

    /// The request frame; `None` (run in-process) for what JSON cannot carry or fds that are not open.
    fn payload(id: &str, args: &[String]) -> Option<Vec<u8>> {
        let cwd = std::env::current_dir().ok()?.to_str()?.to_owned();
        let mut env = Vec::new();
        for (k, v) in std::env::vars_os() {
            env.push([k.to_str()?.to_owned(), v.to_str()?.to_owned()]);
        }
        if (0..3).any(|fd| unsafe { libc::fcntl(fd, libc::F_GETFD) } < 0) {
            return None;
        }
        let umask = unsafe {
            let m = libc::umask(0o022);
            libc::umask(m);
            m
        };
        let req = json!({
            "proto": PROTO, "op": "run", "build": id, "argv": args, "cwd": cwd, "env": env, "umask": umask as u32,
            "agx_stamp": neoblender_render::tonemap::agx_daemon_stamp()?,
        });
        Some(req.to_string().into_bytes())
    }

    #[cfg(test)]
    fn request(paths: &Paths, id: &str, args: &[String]) -> Outcome {
        send_request(paths, &payload(id, args).unwrap())
    }

    fn send_request(paths: &Paths, payload: &[u8]) -> Outcome {
        let Ok(sock) = UnixStream::connect(&paths.sock) else {
            return Outcome::Absent;
        };
        if send_frame(&sock, payload, &[0, 1, 2]).is_err() {
            return Outcome::Absent;
        }
        let mut lines = BufReader::new(&sock);
        let mut line = String::new();
        loop {
            line.clear();
            match lines.read_line(&mut line) {
                Ok(n) if n > 0 => {}
                // The daemon went away (crash, idle exit, stop): run in-process; outputs are simply rewritten.
                _ => return Outcome::Absent,
            }
            let Ok(v) = serde_json::from_str::<Value>(&line) else {
                return Outcome::Absent;
            };
            match v["t"].as_str() {
                Some("started") => {}
                Some("exit") => {
                    return match v["code"].as_i64() {
                        Some(code) => Outcome::Done(code as i32),
                        None => Outcome::Absent,
                    }
                }
                Some("busy") => {
                    return Outcome::Busy(Duration::from_millis(v["retry_ms"].as_u64().unwrap_or(0).min(1000)));
                }
                _ => return Outcome::Declined,
            }
        }
    }

    fn idle_from_env(default: u64) -> u64 {
        std::env::var("NEOBLENDER_DAEMON_IDLE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(default)
    }

    /// Starts `exe daemon run` detached: own session, stdio on /dev/null and the log, no inherited descriptors
    /// (a harness waiting for its pipes to close must not wait for the daemon).
    fn spawn_daemon(exe: &Path, paths: &Paths, idle: u64) -> Result<std::process::Child, String> {
        secure_dir(&paths.dir, true)?;
        let log = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&paths.log)
            .map_err(|e| format!("{}: {e}", paths.log.display()))?;
        let mut cmd = std::process::Command::new(exe);
        cmd.args(["daemon", "run", "--idle-timeout", &idle.to_string()])
            .env("NEOBLENDER_DAEMON_DIR", &paths.dir)
            .current_dir("/")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(log);
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                let max = libc::sysconf(libc::_SC_OPEN_MAX).clamp(256, 4096) as RawFd;
                for fd in 3..max {
                    libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
                }
                Ok(())
            });
        }
        cmd.spawn().map_err(|e| format!("start daemon: {e}"))
    }

    // ---------------------------------------------------------------------------------------------
    // `neoblender daemon ...`
    // ---------------------------------------------------------------------------------------------

    pub(super) fn command(args: &[String]) -> Result<(), String> {
        let sub = args.first().map(String::as_str).unwrap_or("status");
        let mut idle = None;
        let mut all = false;
        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--idle-timeout" => {
                    let v = args.get(i + 1).ok_or("--idle-timeout requires a value (seconds, 0 = never)")?;
                    idle = Some(
                        v.parse::<u64>()
                            .map_err(|_| format!("invalid value '{v}' for --idle-timeout"))?,
                    );
                    i += 2;
                }
                "--all" => {
                    all = true;
                    i += 1;
                }
                other => return Err(format!("unknown daemon option '{other}' (usage: neoblender daemon start|stop|status|run [--idle-timeout SECS] [--all])")),
            }
        }
        let exe = own_exe().ok_or("cannot locate the neoblender executable")?;
        let id = build_id_of(&exe).ok_or("cannot read the neoblender executable")?;
        let paths = Paths::new(runtime_dir(), &id);
        match sub {
            "start" => start(&exe, &paths, &id, idle.unwrap_or_else(|| idle_from_env(IDLE_EXPLICIT))),
            "stop" => stop(&paths, &id, all),
            "status" => {
                let st = control(&paths, &id, "status");
                show(st.is_some(), st.unwrap_or_else(|| json!({"socket": paths.sock})), "");
                Ok(())
            }
            "run" => serve(&exe, &paths, &id, idle.unwrap_or_else(|| idle_from_env(IDLE_EXPLICIT))),
            other => Err(format!(
                "unknown daemon command '{other}' (usage: neoblender daemon start|stop|status|run)"
            )),
        }
    }

    fn show(running: bool, mut st: Value, what: &str) {
        st["running"] = json!(running);
        if json_mode() {
            report_field("daemon", st);
            return;
        }
        if !running {
            println!("neoblender daemon: not running{what}");
            return;
        }
        println!(
            "neoblender daemon: running{what} (pid {}, build {}, warm-up {:.0} ms, {} requests served, idle timeout {})\n  socket {}",
            st["pid"],
            st["build"].as_str().unwrap_or("?"),
            st["warm_ms"].as_f64().unwrap_or(0.0),
            st["served"],
            match st["idle_timeout_s"].as_u64() {
                Some(0) | None => "none".to_string(),
                Some(s) => format!("{s} s"),
            },
            st["socket"].as_str().unwrap_or("?"),
        );
    }

    fn start(exe: &Path, paths: &Paths, id: &str, idle: u64) -> Result<(), String> {
        if let Some(st) = control(paths, id, "status") {
            if st["ready"] == true {
                show(true, st, " (already)");
                return Ok(());
            }
        }
        let mut child = spawn_daemon(exe, paths, idle)?;
        let t = Instant::now();
        loop {
            if let Some(st) = control(paths, id, "status") {
                if st["ready"] == true {
                    show(true, st, "");
                    return Ok(());
                }
            }
            if let Ok(Some(status)) = child.try_wait() {
                // Another start won the race: that daemon is the one to use.
                if let Some(st) = control(paths, id, "status") {
                    show(true, st, "");
                    return Ok(());
                }
                let log = std::fs::read_to_string(&paths.log).unwrap_or_default();
                let tail: Vec<&str> = log.lines().rev().take(5).collect();
                return Err(format!(
                    "the daemon exited during start-up ({status}); log {}: {}",
                    paths.log.display(),
                    tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
                ));
            }
            if t.elapsed() > Duration::from_secs(120) {
                return Err(format!(
                    "the daemon did not become ready within 120 s; see {}",
                    paths.log.display()
                ));
            }
            std::thread::sleep(Duration::from_millis(15));
        }
    }

    fn stop(paths: &Paths, id: &str, all: bool) -> Result<(), String> {
        let mut socks = vec![paths.sock.clone()];
        if all {
            if let Ok(rd) = std::fs::read_dir(&paths.dir) {
                socks.extend(
                    rd.flatten()
                        .map(|e| e.path())
                        .filter(|p| p.extension().is_some_and(|x| x == "sock") && *p != paths.sock),
                );
            }
        }
        let mut stopped = Vec::new();
        for sock in socks {
            let stem = sock.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_owned();
            let p = Paths::new(paths.dir.clone(), &stem);
            let Some(st) = control(&p, id, "stop") else { continue };
            let pid = st["pid"].as_i64().unwrap_or(0) as libc::pid_t;
            // Wait for it to finish a running request and exit.
            let t = Instant::now();
            while pid > 0 && unsafe { libc::kill(pid, 0) } == 0 && t.elapsed() < Duration::from_secs(600) {
                std::thread::sleep(Duration::from_millis(10));
            }
            stopped.push(json!({"pid": pid, "build": stem}));
        }
        if json_mode() {
            report_field("daemon", json!({"running": false, "stopped": stopped}));
        } else if stopped.is_empty() {
            println!("neoblender daemon: not running");
        } else {
            for s in &stopped {
                println!("neoblender daemon: stopped pid {}", s["pid"]);
            }
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------------
    // daemon
    // ---------------------------------------------------------------------------------------------

    struct State {
        ready: bool,
        busy: bool,
        stopping: bool,
        served: u64,
        declined: u64,
        last: Instant,
        warm_ms: f64,
        gpu: Option<String>,
    }

    struct Shared {
        state: Mutex<State>,
        sock: PathBuf,
        sock_ino: u64,
        log: Mutex<std::fs::File>,
    }

    impl Shared {
        fn log(&self, msg: &str) {
            if let Ok(mut f) = self.log.lock() {
                let _ = writeln!(f, "neoblender daemon[{}]: {msg}", std::process::id());
            }
        }
        /// Records a request's outcome and answers its caller in one step, under the state lock: whatever the
        /// caller does next (`daemon status`, its next command) finds the daemon idle and the request counted.
        /// Counting after the answer let a `status` sent the moment a command returned see the old count (CI saw
        /// `served` 0 after a served command), and a next command find the daemon still busy.
        fn settle(&self, sock: &UnixStream, ran: bool, quit: Option<&str>, answer: Value) {
            let mut st = self.state.lock().unwrap();
            st.busy = false;
            if ran {
                st.served += 1;
            } else {
                st.declined += 1;
            }
            st.last = Instant::now();
            if quit.is_some() {
                // New requests are declined from now on and run in-process; the main loop exits next.
                st.stopping = true;
            }
            let _ = reply(sock, answer);
        }
        /// Leaves for good: the socket goes first so new clients run in-process straight away.
        fn exit(&self, why: &str) -> ! {
            if std::fs::symlink_metadata(&self.sock).is_ok_and(|m| m.ino() == self.sock_ino) {
                let _ = std::fs::remove_file(&self.sock);
            }
            self.log(&format!("exit: {why}"));
            std::process::exit(0)
        }
    }

    struct Job {
        sock: UnixStream,
        req: Value,
        fds: Vec<OwnedFd>,
    }

    fn serve(exe: &Path, paths: &Paths, id: &str, idle: u64) -> Result<(), String> {
        secure_dir(&paths.dir, true)?;
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .mode(0o600)
            .open(&paths.lock)
            .map_err(|e| format!("{}: {e}", paths.lock.display()))?;
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(format!(
                "a daemon for this build is already running ({})",
                paths.sock.display()
            ));
        }
        let _ = std::fs::remove_file(&paths.sock);
        let listener = unsafe {
            let old = libc::umask(0o177);
            let l = UnixListener::bind(&paths.sock);
            libc::umask(old);
            l
        }
        .map_err(|e| format!("bind {}: {e}", paths.sock.display()))?;
        let sock_ino = std::fs::metadata(&paths.sock).map(|m| m.ino()).unwrap_or(0);
        let log = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(&paths.log)
            .map_err(|e| format!("{}: {e}", paths.log.display()))?;
        let _ = std::env::set_current_dir("/");
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                ready: false,
                busy: true,
                stopping: false,
                served: 0,
                declined: 0,
                last: Instant::now(),
                warm_ms: 0.0,
                gpu: None,
            }),
            sock: paths.sock.clone(),
            sock_ino,
            log: Mutex::new(log),
        });
        shared.log(&format!(
            "listening on {} (build {id}, idle timeout {idle} s)",
            paths.sock.display()
        ));
        let base_env: Vec<(OsString, OsString)> = std::env::vars_os().collect();
        let started_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let info = json!({
            "pid": std::process::id(), "build": id, "version": env!("CARGO_PKG_VERSION"),
            "exe": exe, "socket": paths.sock, "idle_timeout_s": idle, "started_unix": started_unix,
        });

        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        {
            let shared = shared.clone();
            let base: HashMap<String, String> = base_env
                .iter()
                .filter_map(|(k, v)| Some((k.to_str()?.to_owned(), v.to_str()?.to_owned())))
                .collect();
            let id = id.to_owned();
            let info = info.clone();
            let agx_stamp = neoblender_render::tonemap::agx_daemon_stamp();
            std::thread::Builder::new()
                .name("daemon-accept".into())
                .spawn(move || accept_loop(listener, shared, tx, &id, &base, &info, agx_stamp))
                .map_err(|e| e.to_string())?;
        }
        {
            let shared = shared.clone();
            let exe = exe.to_owned();
            let id = id.to_owned();
            std::thread::Builder::new()
                .name("daemon-timer".into())
                .spawn(move || timer_loop(&shared, &exe, &id, idle))
                .map_err(|e| e.to_string())?;
        }

        let t = Instant::now();
        warm_up();
        let gpu = neoblender_render::gpu_device_name();
        {
            let mut st = shared.state.lock().unwrap();
            st.gpu = gpu;
            st.warm_ms = t.elapsed().as_secs_f64() * 1e3;
            st.ready = true;
            st.busy = false;
            st.last = Instant::now();
            shared.log(&format!("ready after {:.0} ms warm-up", st.warm_ms));
        }

        // Requests run here, on the main thread, one at a time.
        let saved = [0, 1, 2].map(|fd| unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) });
        while let Ok(job) = rx.recv() {
            // `run_job` has already counted the request and answered its caller (`Shared::settle`).
            let quit = run_job(job, &base_env, &saved, &shared);
            if let Some(why) = quit {
                shared.exit(why);
            }
            if shared.state.lock().unwrap().stopping {
                shared.exit("stop requested");
            }
        }
        shared.exit("acceptor ended")
    }

    /// Everything a first render would initialise: device start-up through the render crate's resident
    /// hook (Metal today; other back ends plug in there), then one tiny render through the normal entry point,
    /// which waits for that start-up and builds the lazily created state (kernels, denoiser, thread pool, LUTs).
    fn warm_up() {
        neoblender_render::prepare_resident();
        let mut session = neoblender_dsl::SceneSession::new();
        if session
            .eval_script(
                "b = box(1, 1, 1) | mat(\"brushed_steel\")\ncam(\"c\", frame=\"all\")\n",
                true,
            )
            .is_ok()
        {
            let frame = neoblender_kernel::evaluate_frame(&session.scene, session.scene.timeline.start_frame as f64);
            let opts = neoblender_render::PathTraceOptions {
                width: 64,
                height: 48,
                samples: 1,
                ..Default::default()
            };
            let _ = neoblender_render::render_pathtrace_with_stats(&session.scene, &frame, &opts);
        }
    }

    fn timer_loop(shared: &Shared, exe: &Path, id: &str, idle: u64) {
        loop {
            std::thread::sleep(Duration::from_millis(500));
            let mut st = shared.state.lock().unwrap();
            if st.busy {
                continue;
            }
            // Children a command left running (the Blender bridge) would be reparented when a one-shot process
            // exits; here they are reaped once they end. Only between requests (with the state locked, so none
            // starts), never stealing a status a running command waits for.
            while unsafe { libc::waitpid(-1, std::ptr::null_mut(), libc::WNOHANG) } > 0 {}
            if idle > 0 && st.last.elapsed() >= Duration::from_secs(idle) {
                st.stopping = true;
                shared.exit("idle timeout");
            }
            // Rebuilt or replaced executable: this daemon can no longer serve anybody.
            if build_id_of(exe).as_deref() != Some(id) {
                st.stopping = true;
                shared.exit("executable changed");
            }
            if std::fs::symlink_metadata(&shared.sock).map_or(true, |m| m.ino() != shared.sock_ino) {
                st.stopping = true;
                shared.exit("socket removed");
            }
        }
    }

    fn accept_loop(
        listener: UnixListener,
        shared: Arc<Shared>,
        tx: std::sync::mpsc::Sender<Job>,
        id: &str,
        base: &HashMap<String, String>,
        info: &Value,
        agx_stamp: Option<u64>,
    ) {
        for conn in listener.incoming() {
            let Ok(sock) = conn else { continue };
            if !same_user(&sock) {
                continue;
            }
            let _ = sock.set_read_timeout(Some(Duration::from_secs(10)));
            let Ok((req, fds)) = recv_frame(&sock) else { continue };
            let _ = sock.set_read_timeout(None);
            let op = req["op"].as_str().unwrap_or_default();
            let mut st = shared.state.lock().unwrap();
            match op {
                "status" | "ping" => {
                    let mut v = info.clone();
                    v["ready"] = json!(st.ready);
                    v["busy"] = json!(st.busy);
                    v["served"] = json!(st.served);
                    v["declined"] = json!(st.declined);
                    v["warm_ms"] = json!(st.warm_ms);
                    v["gpu"] = json!(st.gpu);
                    v["idle_s"] = json!(st.last.elapsed().as_secs_f64());
                    let _ = reply(&sock, v);
                }
                "stop" => {
                    st.stopping = true;
                    let _ = reply(&sock, json!({"t": "stopping", "pid": std::process::id()}));
                    if !st.busy {
                        shared.exit("stop requested");
                    }
                }
                "run" => {
                    let decline = if req["proto"].as_u64() != Some(PROTO) || req["build"].as_str() != Some(id) {
                        Some("other build".to_string())
                    } else if !st.ready || st.stopping {
                        Some("not ready".into())
                    } else if st.busy {
                        // A cold process pays about the daemon's own warm-up; waiting longer than that is no gain.
                        let retry_ms = st.warm_ms.min(500.0) as u64;
                        let _ = reply(&sock, json!({"t": "busy", "retry_ms": retry_ms}));
                        continue;
                    } else if fds.len() != 3 {
                        Some("missing descriptors".into())
                    } else if !sandbox_compatible(&sock) {
                        Some("caller is sandboxed".into())
                    } else if agx_stamp.is_none() || req["agx_stamp"].as_u64() != agx_stamp {
                        Some("explicit AgX table changed".into())
                    } else {
                        env_mismatch(&req["env"], base)
                    };
                    if let Some(why) = decline {
                        st.declined += 1;
                        let _ = reply(&sock, json!({"t": "declined", "reason": why}));
                        continue;
                    }
                    st.busy = true;
                    if tx.send(Job { sock, req, fds }).is_err() {
                        shared.exit("worker ended");
                    }
                }
                _ => {
                    let _ = reply(&sock, json!({"t": "declined", "reason": "unknown op"}));
                }
            }
        }
    }

    /// Name of the first process-level variable that differs between the request and the daemon.
    fn env_mismatch(env: &Value, base: &HashMap<String, String>) -> Option<String> {
        let Some(env) = env.as_array() else {
            return Some("no environment".into());
        };
        let req: HashMap<&str, &str> = env
            .iter()
            .filter_map(|kv| Some((kv[0].as_str()?, kv[1].as_str()?)))
            .collect();
        let sensitive = |k: &str| PROCESS_PREFIXES.iter().any(|p| k.starts_with(p));
        for (k, v) in &req {
            if sensitive(k) && base.get(*k).map(String::as_str) != Some(*v) {
                return Some(format!("{k} differs from the daemon's"));
            }
        }
        for k in base.keys() {
            if sensitive(k) && !req.contains_key(k.as_str()) {
                return Some(format!("{k} differs from the daemon's"));
            }
        }
        None
    }

    fn same_user(sock: &UnixStream) -> bool {
        peer_uid(sock.as_raw_fd()).is_none_or(|u| u == uid())
    }

    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    fn peer_uid(fd: RawFd) -> Option<u32> {
        let (mut u, mut g) = (0, 0);
        (unsafe { libc::getpeereid(fd, &mut u, &mut g) } == 0).then_some(u)
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn peer_uid(fd: RawFd) -> Option<u32> {
        peer_cred(fd).map(|c| c.uid)
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn peer_cred(fd: RawFd) -> Option<libc::ucred> {
        let mut c: libc::ucred = unsafe { std::mem::zeroed() };
        let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        let r = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                &mut c as *mut _ as *mut libc::c_void,
                &mut len,
            )
        };
        (r == 0).then_some(c)
    }

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "linux",
        target_os = "android"
    )))]
    fn peer_uid(_fd: RawFd) -> Option<u32> {
        None
    }

    /// A caller inside an Agent sandbox must not reach past it through an unsandboxed daemon (the daemon
    /// opens files with its own rights): such requests run in-process, inside the caller's sandbox.
    #[cfg(target_os = "macos")]
    fn sandbox_compatible(sock: &UnixStream) -> bool {
        extern "C" {
            fn sandbox_check(
                pid: libc::pid_t,
                operation: *const libc::c_char,
                filter_type: libc::c_int,
                ...
            ) -> libc::c_int;
        }
        let mut pid: libc::pid_t = 0;
        let mut len = std::mem::size_of::<libc::pid_t>() as libc::socklen_t;
        // SOL_LOCAL / LOCAL_PEERPID from <sys/un.h>.
        const SOL_LOCAL: libc::c_int = 0;
        const LOCAL_PEERPID: libc::c_int = 0x002;
        let r = unsafe {
            libc::getsockopt(
                sock.as_raw_fd(),
                SOL_LOCAL,
                LOCAL_PEERPID,
                &mut pid as *mut _ as *mut libc::c_void,
                &mut len,
            )
        };
        if r != 0 || pid <= 0 {
            return false;
        }
        // Both outside a sandbox, or both inside one (a daemon started by the Agent itself).
        let sandboxed = |p: libc::pid_t| unsafe { sandbox_check(p, std::ptr::null(), 0) } != 0;
        sandboxed(pid) == sandboxed(unsafe { libc::getpid() })
    }

    /// Linux: the caller must share the daemon's mount namespace and not run under a seccomp filter the daemon
    /// lacks (bubblewrap / landlock-style Agent sandboxes).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn sandbox_compatible(sock: &UnixStream) -> bool {
        let Some(c) = peer_cred(sock.as_raw_fd()) else {
            return false;
        };
        let ns = |p: &str| std::fs::read_link(format!("/proc/{p}/ns/mnt")).ok();
        let seccomp = |p: &str| {
            std::fs::read_to_string(format!("/proc/{p}/status"))
                .ok()
                .and_then(|s| s.lines().find(|l| l.starts_with("Seccomp:")).map(str::to_owned))
        };
        let peer = c.pid.to_string();
        ns(&peer).is_some() && ns(&peer) == ns("self") && seccomp(&peer) == seccomp("self")
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "android")))]
    fn sandbox_compatible(_sock: &UnixStream) -> bool {
        true
    }

    /// Ends the daemon when the caller hangs up before its command finished (the caller sends nothing after
    /// its request, so readable means end of file).
    fn watch_caller(sock: &UnixStream, done: &std::sync::atomic::AtomicBool, shared: &Shared) {
        use std::sync::atomic::Ordering;
        while !done.load(Ordering::SeqCst) {
            let mut p = libc::pollfd {
                fd: sock.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            if unsafe { libc::poll(&mut p, 1, 200) } > 0 {
                let mut b = [0u8; 1];
                let n = unsafe { libc::recv(sock.as_raw_fd(), b.as_mut_ptr() as *mut libc::c_void, 1, libc::MSG_PEEK) };
                if n <= 0 && !done.load(Ordering::SeqCst) {
                    if std::fs::symlink_metadata(&shared.sock).is_ok_and(|m| m.ino() == shared.sock_ino) {
                        let _ = std::fs::remove_file(&shared.sock);
                    }
                    shared.log("exit: the caller went away during its command");
                    // Immediately, without unwinding into the running render or flushing the caller's output.
                    unsafe { libc::_exit(1) };
                }
                if n > 0 {
                    return; // protocol violation: stop watching rather than spin
                }
            }
        }
    }

    /// Runs one request with the caller's descriptors, directory, umask and environment. Returns whether it
    /// ran, and a reason to exit afterwards when the process can no longer be trusted (a panic, unflushable
    /// output).
    fn run_job(
        job: Job,
        base_env: &[(OsString, OsString)],
        saved: &[RawFd; 3],
        shared: &Arc<Shared>,
    ) -> Option<&'static str> {
        let Job { sock, req, fds } = job;
        let argv: Option<Vec<String>> = req["argv"]
            .as_array()
            .and_then(|a| a.iter().map(|s| s.as_str().map(str::to_owned)).collect());
        let env: Option<Vec<(String, String)>> = req["env"].as_array().and_then(|a| {
            a.iter()
                .map(|kv| Some((kv[0].as_str()?.to_owned(), kv[1].as_str()?.to_owned())))
                .collect()
        });
        let cwd = req["cwd"].as_str().map(PathBuf::from);
        let (Some(argv), Some(env), Some(cwd)) = (argv, env, cwd) else {
            shared.settle(
                &sock,
                false,
                None,
                json!({"t": "declined", "reason": "malformed request"}),
            );
            return None;
        };
        let valid = |k: &str, v: &str| !k.is_empty() && !k.contains(['=', '\0']) && !v.contains('\0');
        if argv.len() < 2 || !env.iter().all(|(k, v)| valid(k, v)) || std::env::set_current_dir(&cwd).is_err() {
            let _ = std::env::set_current_dir("/");
            shared.settle(
                &sock,
                false,
                None,
                json!({"t": "declined", "reason": "unusable cwd or environment"}),
            );
            return None;
        }
        let base: HashMap<&std::ffi::OsStr, &std::ffi::OsStr> =
            base_env.iter().map(|(k, v)| (k.as_os_str(), v.as_os_str())).collect();
        let want: HashMap<&std::ffi::OsStr, &std::ffi::OsStr> = env
            .iter()
            .map(|(k, v)| (std::ffi::OsStr::new(k), std::ffi::OsStr::new(v)))
            .collect();
        // The daemon's environment equals `base_env` between requests; switch to the caller's and back.
        for k in base.keys() {
            if !want.contains_key(k) {
                std::env::remove_var(k);
            }
        }
        for (k, v) in &want {
            if base.get(k) != Some(v) {
                std::env::set_var(k, v);
            }
        }
        let umask = req["umask"].as_u64().unwrap_or(0o022) as libc::mode_t;
        let old_umask = unsafe { libc::umask(umask) };
        for (fd, theirs) in fds.iter().enumerate() {
            unsafe { libc::dup2(theirs.as_raw_fd(), fd as RawFd) };
        }
        drop(fds);
        let _ = reply(&sock, json!({"t": "started"}));
        // A caller that goes away (Ctrl-C, harness timeout) takes its command with it, as in-process.
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        if let Ok(watch) = sock.try_clone() {
            let (done, shared) = (done.clone(), shared.clone());
            let _ = std::thread::Builder::new()
                .name("daemon-hangup".into())
                .spawn(move || watch_caller(&watch, &done, &shared));
        }

        // Exactly what a fresh process does, minus process start-up.
        neoblender_render::leave_persistent();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::run_main(argv)));
        done.store(true, std::sync::atomic::Ordering::SeqCst);
        let flushed = std::io::stdout().flush().is_ok() && std::io::stderr().flush().is_ok();
        unsafe { libc::fflush(std::ptr::null_mut()) };
        neoblender_render::leave_persistent();

        for (fd, mine) in saved.iter().enumerate() {
            unsafe { libc::dup2(*mine, fd as RawFd) };
        }
        unsafe { libc::umask(old_umask) };
        for (k, v) in &want {
            match base.get(k) {
                Some(b) if b == v => {}
                Some(b) => std::env::set_var(k, b),
                None => std::env::remove_var(k),
            }
        }
        for (k, v) in &base {
            if !want.contains_key(k) {
                std::env::set_var(k, v);
            }
        }
        let _ = std::env::set_current_dir("/");

        let (code, quit) = match result {
            Ok(code) if flushed => (code, None),
            // Output the caller did not take stays in Rust's stdout buffer; never hand it to the next caller.
            Ok(code) => (code, Some("stdout could not be flushed")),
            // Same status as a panicking process; locks may be poisoned, so start afresh next time.
            Err(_) => (101, Some("request panicked")),
        };
        if quit.is_some() {
            shared.log(quit.unwrap_or_default());
        }
        shared.settle(&sock, true, quit, json!({"t": "exit", "code": code}));
        quit
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn tmp_dir(tag: &str) -> PathBuf {
            let d = std::env::temp_dir().join(format!("nbd-unit-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            d
        }

        #[test]
        fn frames_carry_descriptors() {
            let (a, b) = UnixStream::pair().unwrap();
            let big = "x".repeat(300_000);
            let payload = json!({"op": "run", "big": big}).to_string();
            let writer = std::thread::spawn(move || send_frame(&a, payload.as_bytes(), &[0, 1, 2]).unwrap());
            let (v, fds) = recv_frame(&b).unwrap();
            writer.join().unwrap();
            assert_eq!(v["op"], "run");
            assert_eq!(v["big"].as_str().unwrap().len(), 300_000);
            assert_eq!(fds.len(), 3);
        }

        #[test]
        fn insecure_directories_are_refused() {
            let d = tmp_dir("perm");
            secure_dir(&d, true).unwrap();
            assert_eq!(std::fs::metadata(&d).unwrap().permissions().mode() & 0o777, 0o700);
            std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert!(secure_dir(&d, false).is_err());
            let f = d.join("file");
            std::fs::write(&f, "").unwrap();
            assert!(secure_dir(&f, false).is_err());
            let _ = std::fs::remove_dir_all(&d);
        }

        #[test]
        fn process_level_variables_must_match() {
            let base: HashMap<String, String> = [("NB_DEVICE", "gpu"), ("PATH", "/bin")]
                .map(|(k, v)| (k.into(), v.into()))
                .into();
            let env = |pairs: &[(&str, &str)]| json!(pairs.iter().map(|(k, v)| [k, v]).collect::<Vec<_>>());
            assert_eq!(
                env_mismatch(&env(&[("NB_DEVICE", "gpu"), ("PATH", "/usr/bin")]), &base),
                None
            );
            assert!(env_mismatch(&env(&[("NB_DEVICE", "cpu")]), &base).is_some());
            assert!(env_mismatch(&env(&[("PATH", "/bin")]), &base).is_some());
            assert!(env_mismatch(&env(&[("NB_DEVICE", "gpu"), ("HB_DENOISER", "oidn")]), &base).is_some());
        }

        #[test]
        fn build_id_tracks_the_file() {
            let d = tmp_dir("id");
            std::fs::create_dir_all(&d).unwrap();
            let f = d.join("bin");
            std::fs::write(&f, "one").unwrap();
            let a = build_id_of(&f).unwrap();
            assert_eq!(build_id_of(&f).unwrap(), a);
            std::fs::write(&f, "three").unwrap();
            assert_ne!(build_id_of(&f).unwrap(), a);
            let _ = std::fs::remove_dir_all(&d);
        }

        /// A daemon of another build (or protocol) declines; the client then runs in-process.
        #[test]
        fn other_builds_are_declined() {
            let d = tmp_dir("build");
            secure_dir(&d, true).unwrap();
            let paths = Paths::new(d.clone(), "aaaaaaaaaaaaaaaa");
            let listener = UnixListener::bind(&paths.sock).unwrap();
            let server = std::thread::spawn(move || {
                let (sock, _) = listener.accept().unwrap();
                let (req, fds) = recv_frame(&sock).unwrap();
                assert_eq!(fds.len(), 3);
                let ok = req["build"] == "aaaaaaaaaaaaaaaa";
                reply(&sock, json!({"t": if ok { "exit" } else { "declined" }, "code": 0})).unwrap();
                ok
            });
            let args = vec!["neoblender".to_string(), "eval".into(), "x.nb".into()];
            assert!(matches!(request(&paths, "bbbbbbbbbbbbbbbb", &args), Outcome::Declined));
            assert!(!server.join().unwrap());
            let _ = std::fs::remove_dir_all(&d);
        }

        #[test]
        fn missing_daemon_is_absent() {
            let d = tmp_dir("absent");
            secure_dir(&d, true).unwrap();
            let paths = Paths::new(d.clone(), "cccccccccccccccc");
            let args = vec!["neoblender".to_string(), "eval".into()];
            assert!(matches!(request(&paths, "cccccccccccccccc", &args), Outcome::Absent));
            // A stale socket file nobody listens on.
            drop(UnixListener::bind(&paths.sock).unwrap());
            assert!(matches!(request(&paths, "cccccccccccccccc", &args), Outcome::Absent));
            let _ = std::fs::remove_dir_all(&d);
        }

        /// A daemon that dies after accepting (crash, idle exit) means "run it yourself".
        #[test]
        fn lost_daemon_is_absent() {
            let d = tmp_dir("lost");
            secure_dir(&d, true).unwrap();
            let paths = Paths::new(d.clone(), "dddddddddddddddd");
            let listener = UnixListener::bind(&paths.sock).unwrap();
            let server = std::thread::spawn(move || {
                let (sock, _) = listener.accept().unwrap();
                let _ = recv_frame(&sock).unwrap();
                reply(&sock, json!({"t": "started"})).unwrap();
            });
            let args = vec!["neoblender".to_string(), "eval".into()];
            assert!(matches!(request(&paths, "dddddddddddddddd", &args), Outcome::Absent));
            server.join().unwrap();
            let _ = std::fs::remove_dir_all(&d);
        }
    }
}

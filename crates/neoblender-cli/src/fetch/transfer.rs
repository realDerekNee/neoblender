//! One HTTP exchange through the system `curl`, driven as a subprocess.
//!
//! Why curl and not a Rust HTTP/TLS crate: NeoBlender ships one small binary and has no HTTP or TLS dependency;
//! curl is part of macOS, Windows 10+ and nearly every Linux, uses the system's TLS and certificate store, and
//! every decision stays here, where it is testable without the network:
//! - `-q` first (no `.curlrc`), `--proto =https`, `--globoff`, no `--location` (each redirect comes back here
//!   and is checked by `url::next_hop`), no proxy (`--noproxy '*'` and proxy variables removed: a proxy would
//!   resolve the name itself).
//! - Pinning: `--connect-to ::PIN:port` sends *every* connection, whatever host curl reads from the URL, to a
//!   name that only `--resolve PIN:port:<checked addresses>` defines (`.invalid` never resolves in DNS). TLS SNI,
//!   the certificate check and the Host header keep the URL's host name. The address curl actually used
//!   (`%{remote_ip}`) must be one of the checked ones.
//! - curl writes only to its stdout pipe (`--dump-header - --output -`, `--no-buffer`), which this code reads:
//!   headers first (status, `Location`, `Content-Length` decided before any body byte is kept), then the body
//!   into the hidden temporary file, with the size cap, stall and total limits enforced here (curl's own
//!   `--max-filesize`, `--speed-time` and `--max-time` are a second layer) and the type checked on the first
//!   bytes. curl is killed the moment anything is refused; it never writes a file.

use super::sniff::{self, Kind, SNIFF_LEN};
use super::url::HttpsUrl;
use super::Refusal;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, RecvTimeoutError};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// The name every connection is sent to; only `--resolve` defines it.
const PIN_HOST: &str = "nbfetch-pin.invalid";
/// Oldest curl with everything used here (`%{stderr}` in `--write-out` is 7.63.0).
const MIN_CURL: (u32, u32) = (7, 63);
/// First word of the line curl writes to stderr when the transfer ends.
const DONE_TAG: &str = "nbfetch-done";
const MAX_HEADER_BYTES: usize = 64 * 1024;
/// Environment variables removed for the curl process.
const SCRUBBED_ENV: &[&str] = &[
    "http_proxy",
    "HTTP_PROXY",
    "https_proxy",
    "HTTPS_PROXY",
    "all_proxy",
    "ALL_PROXY",
    "no_proxy",
    "NO_PROXY",
    "CURL_HOME",
    "SSLKEYLOGFILE",
];

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Make Ctrl-C / SIGTERM / SIGHUP stop a running download cleanly (temporary file removed) instead of killing
/// the process mid-write. For the CLI command only.
pub(crate) fn install_interrupt_handler() {
    #[cfg(unix)]
    {
        extern "C" fn on_signal(_: libc::c_int) {
            INTERRUPTED.store(true, Ordering::SeqCst);
        }
        let handler = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
            unsafe {
                libc::signal(sig, handler);
            }
        }
    }
}

fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::SeqCst)
}

pub(crate) struct Limits {
    pub max_bytes: u64,
    pub stall: Duration,
    pub deadline: Instant,
}

pub(crate) enum HopEnd {
    Redirect { status: u16, location: Option<String> },
    Body(Body),
}

#[derive(Debug)]
pub(crate) struct Body {
    pub bytes: u64,
}

fn human(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{bytes} bytes")
    }
}

fn secs(d: Duration) -> String {
    format!("{:.3}", d.as_secs_f64().max(0.001))
}

/// The complete curl command line for one hop (without the program).
pub(crate) fn curl_args(url: &HttpsUrl, addrs: &[IpAddr], limits: &Limits, now: Instant) -> Vec<String> {
    let remaining = limits.deadline.saturating_duration_since(now);
    let list: Vec<String> = addrs
        .iter()
        .map(|a| match a {
            IpAddr::V4(v4) => v4.to_string(),
            IpAddr::V6(v6) => format!("[{v6}]"),
        })
        .collect();
    let port = url.port;
    let mut a: Vec<String> = Vec::new();
    let mut push = |items: &[&str]| a.extend(items.iter().map(|s| s.to_string()));
    push(&["-q", "--silent", "--show-error", "--no-buffer", "--globoff"]);
    push(&["--proto", "=https", "--proto-redir", "=https", "--max-redirs", "0"]);
    push(&["--noproxy", "*", "--tlsv1.2"]);
    push(&["--connect-to", &format!("::{PIN_HOST}:{port}")]);
    push(&["--resolve", &format!("{PIN_HOST}:{port}:{}", list.join(","))]);
    push(&["--connect-timeout", &secs(limits.stall.min(remaining))]);
    push(&["--max-time", &secs(remaining)]);
    push(&[
        "--speed-limit",
        "1",
        "--speed-time",
        &limits.stall.as_secs().max(1).to_string(),
    ]);
    push(&["--max-filesize", &limits.max_bytes.to_string()]);
    push(&["--user-agent", concat!("neoblender/", env!("CARGO_PKG_VERSION"))]);
    push(&["--dump-header", "-", "--output", "-"]);
    push(&[
        "--write-out",
        &format!("%{{stderr}}\\n{DONE_TAG} %{{http_code}} %{{size_download}} %{{remote_ip}}\\n"),
    ]);
    push(&["--url", &url.as_string()]);
    a
}

/// Check `curl --version` output: new enough and built with https.
pub(crate) fn check_curl_version(out: &str) -> Result<(), String> {
    let first = out.lines().next().unwrap_or("");
    let ver = first
        .strip_prefix("curl ")
        .and_then(|r| r.split_whitespace().next())
        .ok_or_else(|| format!("unexpected `curl --version` output: {first:?}"))?;
    let mut nums = ver.split(['.', '-']).map(|n| n.parse::<u32>().unwrap_or(0));
    let (major, minor) = (nums.next().unwrap_or(0), nums.next().unwrap_or(0));
    if (major, minor) < MIN_CURL {
        return Err(format!(
            "curl {ver} is too old; {}.{} or newer is needed",
            MIN_CURL.0, MIN_CURL.1
        ));
    }
    let https = out
        .lines()
        .find_map(|l| l.strip_prefix("Protocols:"))
        .is_some_and(|p| p.split_whitespace().any(|p| p == "https"));
    if !https {
        return Err(format!("curl {ver} was built without https support"));
    }
    Ok(())
}

/// The system curl (checked once per process).
pub(crate) fn find_curl() -> Result<PathBuf, Refusal> {
    static FOUND: OnceLock<Result<PathBuf, Refusal>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            let mut candidates: Vec<PathBuf> = Vec::new();
            #[cfg(windows)]
            if let Some(root) = std::env::var_os("SystemRoot") {
                candidates.push(PathBuf::from(root).join("System32").join("curl.exe"));
            }
            #[cfg(unix)]
            candidates.push(PathBuf::from("/usr/bin/curl"));
            candidates.push(PathBuf::from(if cfg!(windows) { "curl.exe" } else { "curl" }));
            let mut why = "curl was not found".to_string();
            for c in candidates {
                if c.is_absolute() && !c.is_file() {
                    continue;
                }
                let out = Command::new(&c)
                    .arg("--version")
                    .stdin(Stdio::null())
                    .stderr(Stdio::null())
                    .output();
                match out {
                    Ok(o) if o.status.success() => match check_curl_version(&String::from_utf8_lossy(&o.stdout)) {
                        Ok(()) => return Ok(c),
                        Err(e) => why = e,
                    },
                    Ok(o) => why = format!("`{} --version` failed ({})", c.display(), o.status),
                    Err(e) => why = format!("could not run {}: {e}", c.display()),
                }
            }
            Err(Refusal::new(
                "no_curl",
                format!("{why}; downloads use the system curl (part of macOS, Windows 10+ and most Linux systems: install it from the package manager)"),
            ))
        })
        .clone()
}

/// A response header block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Head {
    pub status: u16,
    pub location: Option<String>,
    pub content_length: Option<u64>,
}

fn bad_response(msg: impl Into<String>) -> Refusal {
    Refusal::new("bad_response", msg)
}

/// Parse one header block as curl prints it (`HTTP/1.1 200 OK`, `HTTP/2 302`, then `name: value` lines).
pub(crate) fn parse_head(block: &[u8]) -> Result<Head, Refusal> {
    let text = String::from_utf8_lossy(block);
    let mut lines = text.split('\n').map(|l| l.trim_end_matches('\r'));
    let status_line = lines.next().unwrap_or("");
    let mut parts = status_line.split_whitespace();
    let status = match (parts.next(), parts.next()) {
        (Some(v), Some(code)) if v.starts_with("HTTP/") && code.len() == 3 => {
            code.parse::<u16>().ok().filter(|c| (100..=599).contains(c))
        }
        _ => None,
    }
    .ok_or_else(|| bad_response(format!("not an HTTP status line: {status_line:?}")))?;
    let mut head = Head {
        status,
        location: None,
        content_length: None,
    };
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-length") {
            let n = (!value.is_empty() && value.bytes().all(|c| c.is_ascii_digit()))
                .then(|| value.parse::<u64>().ok())
                .flatten()
                .ok_or_else(|| bad_response(format!("invalid Content-Length {value:?}")))?;
            if head.content_length.is_some_and(|m| m != n) {
                return Err(bad_response("conflicting Content-Length headers"));
            }
            head.content_length = Some(n);
        } else if name.eq_ignore_ascii_case("location") {
            if head.location.as_deref().is_some_and(|l| l != value) {
                return Err(bad_response("conflicting Location headers"));
            }
            head.location = Some(value.to_string());
        }
    }
    Ok(head)
}

/// End of the first header block in `buf`: (block length, start of what follows).
fn find_blank(buf: &[u8]) -> Option<(usize, usize)> {
    let crlf = buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| (i, i + 4));
    let lf = buf.windows(2).position(|w| w == b"\n\n").map(|i| (i, i + 2));
    match (crlf, lf) {
        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
        (a, b) => a.or(b),
    }
}

/// The line curl writes when the transfer ends: status, body bytes, address used.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Done {
    pub status: u16,
    pub size: u64,
    pub ip: Option<IpAddr>,
}

pub(crate) fn parse_done(stderr: &str) -> Option<Done> {
    let line = stderr.lines().rev().find_map(|l| l.trim().strip_prefix(DONE_TAG))?;
    let mut p = line.split_whitespace();
    let status = p.next()?.parse().ok()?;
    let size = p.next()?.parse().ok()?;
    let ip = p.next().and_then(|s| {
        s.trim_start_matches('[')
            .trim_end_matches(']')
            .split('%')
            .next()?
            .parse()
            .ok()
    });
    Some(Done { status, size, ip })
}

/// What curl's exit status means, when this code did not stop it itself.
pub(crate) fn curl_failure(code: Option<i32>, stderr: &str, host: &str) -> Refusal {
    let detail: Vec<&str> = stderr
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with(DONE_TAG))
        .collect();
    let detail = detail.join(" ");
    let (code, msg) = match code {
        None => ("network", "curl was stopped by a signal".to_string()),
        Some(7) => ("offline", format!("could not connect to {host}")),
        Some(5 | 6) => ("offline", format!("could not resolve {host}")),
        Some(28) => ("timeout", "the transfer hit its time limit".to_string()),
        Some(35 | 51 | 53 | 54 | 58 | 59 | 60 | 64 | 66 | 77 | 80 | 82 | 83 | 90 | 91) => (
            "tls",
            format!("the TLS connection to {host} failed or its certificate did not verify"),
        ),
        Some(63) => ("too_large", "the file is larger than the size cap".to_string()),
        Some(18) => (
            "incomplete",
            "the connection closed before the whole file arrived".to_string(),
        ),
        Some(1 | 3) => ("url", "curl refused the URL".to_string()),
        Some(2 | 4 | 27 | 43) => ("no_curl", "curl could not run this transfer".to_string()),
        Some(c) => ("network", format!("the transfer failed (curl exit {c})")),
    };
    if detail.is_empty() {
        Refusal::new(code, msg)
    } else {
        Refusal::new(code, format!("{msg}: {detail}"))
    }
}

/// The process side of a transfer (real curl, or a fake in tests).
pub(crate) trait Child {
    fn kill(&mut self);
    /// Wait for the process to end; its exit code (`None`: killed by a signal) and stderr.
    fn wait(&mut self) -> (Option<i32>, String);
}

/// Where the body goes.
pub(crate) trait Sink: Write {
    fn truncate_to(&mut self, len: u64) -> io::Result<()>;
}

impl Sink for std::fs::File {
    fn truncate_to(&mut self, len: u64) -> io::Result<()> {
        self.set_len(len)?;
        self.seek(SeekFrom::Start(len)).map(|_| ())
    }
}

impl Sink for Vec<u8> {
    fn truncate_to(&mut self, len: u64) -> io::Result<()> {
        self.truncate(len as usize);
        Ok(())
    }
}

pub(crate) struct Ctx<'a> {
    pub url: &'a HttpsUrl,
    pub kind: Kind,
    pub limits: &'a Limits,
    /// The checked addresses curl was allowed to use.
    pub pinned: &'a [IpAddr],
}

/// Read curl's stdout (headers, then body) and decide. Any refusal kills the process.
pub(crate) fn pump(
    reader: impl Read + Send + 'static,
    child: &mut dyn Child,
    sink: &mut dyn Sink,
    ctx: &Ctx,
) -> Result<HopEnd, Refusal> {
    let (tx, rx) = sync_channel::<io::Result<Vec<u8>>>(8);
    let mut reader = reader;
    std::thread::Builder::new()
        .name("nb-fetch-read".into())
        .spawn(move || loop {
            let mut buf = vec![0u8; 64 * 1024];
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    buf.truncate(n);
                    if tx.send(Ok(buf)).is_err() {
                        break;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    break;
                }
            }
        })
        .map_err(|e| Refusal::new("network", format!("could not start reading the transfer: {e}")))?;
    let mut st = State {
        ctx,
        headers: Some(Vec::new()),
        content_length: None,
        bytes: 0,
        head: Vec::new(),
        checked: false,
    };
    let outcome = st.run(&rx, sink);
    // Let the reader thread see the hang-up and close the pipe before waiting for the process.
    drop(rx);
    match outcome {
        Ok(Some(end)) => {
            child.kill();
            let _ = child.wait();
            Ok(end)
        }
        Err(r) => {
            child.kill();
            let _ = child.wait();
            Err(r)
        }
        Ok(None) => {
            let (code, stderr) = child.wait();
            st.finish(code, &stderr, sink)
        }
    }
}

struct State<'a> {
    ctx: &'a Ctx<'a>,
    /// `Some` while reading headers.
    headers: Option<Vec<u8>>,
    content_length: Option<u64>,
    bytes: u64,
    head: Vec<u8>,
    checked: bool,
}

impl State<'_> {
    /// Until EOF (`Ok(None)`), an early end (`Ok(Some)`: a redirect), or a refusal.
    fn run(
        &mut self,
        rx: &std::sync::mpsc::Receiver<io::Result<Vec<u8>>>,
        sink: &mut dyn Sink,
    ) -> Result<Option<HopEnd>, Refusal> {
        let limits = self.ctx.limits;
        let mut last = Instant::now();
        loop {
            if interrupted() {
                return Err(Refusal::new("interrupted", "the download was interrupted"));
            }
            let now = Instant::now();
            if now >= limits.deadline {
                return Err(Refusal::new("timeout", "the download took longer than its time limit"));
            }
            let idle = now.duration_since(last);
            if idle >= limits.stall {
                return Err(Refusal::new(
                    "timeout",
                    format!("no data arrived for {:.0} s", limits.stall.as_secs_f64()),
                ));
            }
            let wait = (limits.deadline - now)
                .min(limits.stall - idle)
                .min(Duration::from_millis(200));
            match rx.recv_timeout(wait) {
                Ok(Ok(chunk)) => {
                    last = Instant::now();
                    if let Some(end) = self.take(&chunk, sink)? {
                        return Ok(Some(end));
                    }
                }
                Ok(Err(e)) => return Err(Refusal::new("network", format!("reading the transfer failed: {e}"))),
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => return Ok(None),
            }
        }
    }

    fn take(&mut self, chunk: &[u8], sink: &mut dyn Sink) -> Result<Option<HopEnd>, Refusal> {
        let Some(buf) = self.headers.as_mut() else {
            self.feed(chunk, sink)?;
            return Ok(None);
        };
        buf.extend_from_slice(chunk);
        loop {
            let Some((end, rest)) = find_blank(buf) else {
                if buf.len() > MAX_HEADER_BYTES {
                    return Err(bad_response("the response headers are larger than 64 KiB"));
                }
                return Ok(None);
            };
            let head = parse_head(&buf[..end])?;
            let after = buf.split_off(rest);
            if head.status < 200 {
                *buf = after;
                continue;
            }
            let max = self.ctx.limits.max_bytes;
            if (300..400).contains(&head.status) {
                return Ok(Some(HopEnd::Redirect {
                    status: head.status,
                    location: head.location,
                }));
            }
            if head.status != 200 {
                return Err(Refusal::new(
                    format!("http_{}", head.status),
                    format!("{} answered HTTP {}", self.ctx.url.host, head.status),
                ));
            }
            if let Some(cl) = head.content_length.filter(|&cl| cl > max) {
                return Err(Refusal::new(
                    "too_large",
                    format!(
                        "the server declares {} (Content-Length), over the {} cap",
                        human(cl),
                        human(max)
                    ),
                ));
            }
            self.content_length = head.content_length;
            self.headers = None;
            self.feed(&after, sink)?;
            return Ok(None);
        }
    }

    fn feed(&mut self, chunk: &[u8], sink: &mut dyn Sink) -> Result<(), Refusal> {
        if chunk.is_empty() {
            return Ok(());
        }
        let max = self.ctx.limits.max_bytes;
        if self.bytes + chunk.len() as u64 > max {
            return Err(Refusal::new(
                "too_large",
                format!("the file is larger than the {} cap", human(max)),
            ));
        }
        sink.write_all(chunk)
            .map_err(|e| Refusal::new("write", format!("could not write the download: {e}")))?;
        self.bytes += chunk.len() as u64;
        if !self.checked {
            let take = (SNIFF_LEN - self.head.len()).min(chunk.len());
            self.head.extend_from_slice(&chunk[..take]);
            if self.head.len() >= SNIFF_LEN {
                self.checked = true;
                sniff::early_check(&self.head, self.ctx.kind, self.content_length, max)?;
            }
        }
        Ok(())
    }

    /// After EOF: curl's verdict, the end-of-transfer line, lengths, the address used, and the type check of a
    /// short file.
    fn finish(mut self, code: Option<i32>, stderr: &str, sink: &mut dyn Sink) -> Result<HopEnd, Refusal> {
        if interrupted() {
            return Err(Refusal::new("interrupted", "the download was interrupted"));
        }
        let host = self.ctx.url.host.to_string();
        if self.headers.is_some() {
            return Err(match code {
                Some(0) => bad_response(format!("{host} sent no complete HTTP response")),
                c => curl_failure(c, stderr, &host),
            });
        }
        if code != Some(0) {
            return Err(curl_failure(code, stderr, &host));
        }
        let done = parse_done(stderr).ok_or_else(|| {
            Refusal::new(
                "no_curl",
                "curl did not report the end of the transfer (curl 7.63 or newer is needed)",
            )
        })?;
        if !done.ip.is_some_and(|ip| self.ctx.pinned.contains(&ip)) {
            return Err(Refusal::new(
                "address_mismatch",
                format!(
                    "curl connected to {} instead of the checked address",
                    done.ip.map_or("an unknown address".to_string(), |ip| ip.to_string())
                ),
            ));
        }
        if done.size < self.bytes {
            // HTTP trailers, which curl prints after the body: not part of the file.
            sink.truncate_to(done.size)
                .map_err(|e| Refusal::new("write", format!("could not write the download: {e}")))?;
            self.bytes = done.size;
            self.head.truncate(done.size as usize);
        } else if done.size > self.bytes {
            return Err(Refusal::new(
                "incomplete",
                format!("received {} of {} bytes", self.bytes, done.size),
            ));
        }
        if let Some(cl) = self.content_length.filter(|&cl| cl != self.bytes) {
            return Err(Refusal::new(
                "incomplete",
                format!("received {} of the {} bytes the server declared", self.bytes, cl),
            ));
        }
        if !self.checked {
            sniff::early_check(
                &self.head,
                self.ctx.kind,
                self.content_length,
                self.ctx.limits.max_bytes,
            )?;
        }
        Ok(HopEnd::Body(Body { bytes: self.bytes }))
    }
}

struct CurlChild {
    child: std::process::Child,
    stderr: Option<std::thread::JoinHandle<String>>,
}

impl Child for CurlChild {
    fn kill(&mut self) {
        let _ = self.child.kill();
    }

    fn wait(&mut self) -> (Option<i32>, String) {
        let code = self.child.wait().ok().and_then(|s| s.code());
        let stderr = self.stderr.take().and_then(|h| h.join().ok()).unwrap_or_default();
        (code, stderr)
    }
}

fn spawn(curl: &Path, args: &[String]) -> io::Result<std::process::Child> {
    let mut cmd = Command::new(curl);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for v in SCRUBBED_ENV {
        cmd.env_remove(v);
    }
    let mut tries = 0;
    loop {
        match cmd.spawn() {
            // ETXTBSY: an executable that was just written (a test's fake curl) and is briefly held open by a
            // concurrent fork elsewhere in the process.
            Err(e) if e.raw_os_error() == Some(26) && cfg!(unix) && tries < 20 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(25));
            }
            r => return r,
        }
    }
}

/// One request: run curl pinned to `addrs` and pump its output into `file`.
pub(crate) fn run_hop(
    curl: &Path,
    url: &HttpsUrl,
    addrs: &[IpAddr],
    kind: Kind,
    limits: &Limits,
    file: &mut std::fs::File,
) -> Result<HopEnd, Refusal> {
    let args = curl_args(url, addrs, limits, Instant::now());
    let mut child =
        spawn(curl, &args).map_err(|e| Refusal::new("no_curl", format!("could not run {}: {e}", curl.display())))?;
    let (Some(stdout), Some(mut stderr)) = (child.stdout.take(), child.stderr.take()) else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(Refusal::new("no_curl", "curl's output pipes are missing"));
    };
    let err_thread = std::thread::Builder::new()
        .name("nb-fetch-stderr".into())
        .spawn(move || {
            let mut kept = Vec::new();
            let mut buf = [0u8; 4096];
            while let Ok(n) = stderr.read(&mut buf) {
                if n == 0 {
                    break;
                }
                if kept.len() < 64 * 1024 {
                    kept.extend_from_slice(&buf[..n]);
                }
            }
            String::from_utf8_lossy(&kept).into_owned()
        });
    let mut proc = CurlChild {
        child,
        stderr: err_thread.ok(),
    };
    let ctx = Ctx {
        url,
        kind,
        limits,
        pinned: addrs,
    };
    pump(stdout, &mut proc, file, &ctx)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    const PUBLIC: &str = "93.184.215.14";

    fn url() -> HttpsUrl {
        super::super::url::parse("https://dl.example.org/a/sky.hdr").unwrap()
    }

    fn limits(max: u64, stall_ms: u64, total_ms: u64) -> Limits {
        Limits {
            max_bytes: max,
            stall: Duration::from_millis(stall_ms),
            deadline: Instant::now() + Duration::from_millis(total_ms),
        }
    }

    #[derive(Default, Clone)]
    struct Fake {
        killed: Arc<Mutex<bool>>,
        code: Option<i32>,
        stderr: String,
    }

    impl Child for Fake {
        fn kill(&mut self) {
            *self.killed.lock().unwrap() = true;
        }
        fn wait(&mut self) -> (Option<i32>, String) {
            (self.code, self.stderr.clone())
        }
    }

    fn done(size: usize) -> String {
        format!("curl: (0) fine\n{DONE_TAG} 200 {size} {PUBLIC}\n")
    }

    /// A reader that yields the given chunks, sleeping before each when asked, and then (optionally) endless
    /// bytes.
    struct Script {
        steps: Vec<(u64, Vec<u8>)>,
        endless: Option<u8>,
    }

    impl Read for Script {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            if self.steps.is_empty() {
                return match self.endless {
                    Some(b) => {
                        out.fill(b);
                        Ok(out.len())
                    }
                    None => Ok(0),
                };
            }
            let (sleep, mut data) = self.steps.remove(0);
            std::thread::sleep(Duration::from_millis(sleep));
            let n = data.len().min(out.len());
            out[..n].copy_from_slice(&data[..n]);
            if n < data.len() {
                self.steps.insert(0, (0, data.split_off(n)));
            }
            Ok(n)
        }
    }

    fn run(stream: Script, fake: &mut Fake, kind: Kind, lim: &Limits) -> (Result<HopEnd, Refusal>, Vec<u8>) {
        let u = url();
        let pinned: Vec<IpAddr> = vec![PUBLIC.parse().unwrap()];
        let ctx = Ctx {
            url: &u,
            kind,
            limits: lim,
            pinned: &pinned,
        };
        let mut sink = Vec::new();
        let r = pump(stream, fake, &mut sink, &ctx);
        (r, sink)
    }

    fn once(bytes: &[u8]) -> Script {
        Script {
            steps: vec![(0, bytes.to_vec())],
            endless: None,
        }
    }

    const HDR: &[u8] = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\nabcd";

    fn ok_response(body: &[u8]) -> Vec<u8> {
        let mut v = format!(
            "HTTP/2 200 \r\ncontent-type: image/png\r\ncontent-length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        v.extend_from_slice(body);
        v
    }

    #[test]
    fn arguments_pin_the_address_and_never_write_files() {
        let lim = limits(1000, 30_000, 600_000);
        let u = super::super::url::parse("https://dl.example.org:8443/a/b%20c.hdr?x=1").unwrap();
        let addrs: Vec<IpAddr> = vec!["104.26.1.167".parse().unwrap(), "2606:4700::1".parse().unwrap()];
        let a = curl_args(&u, &addrs, &lim, Instant::now());
        assert_eq!(a[0], "-q", "no .curlrc: -q must come first");
        let val = |flag: &str| a.iter().position(|x| x == flag).map(|i| a[i + 1].as_str());
        assert_eq!(val("--proto"), Some("=https"));
        assert_eq!(val("--proto-redir"), Some("=https"));
        assert_eq!(val("--connect-to"), Some("::nbfetch-pin.invalid:8443"));
        assert_eq!(
            val("--resolve"),
            Some("nbfetch-pin.invalid:8443:104.26.1.167,[2606:4700::1]")
        );
        assert_eq!(val("--noproxy"), Some("*"));
        assert_eq!(val("--max-filesize"), Some("1000"));
        assert_eq!(val("--speed-time"), Some("30"));
        assert_eq!(val("--dump-header"), Some("-"));
        assert_eq!(val("--output"), Some("-"));
        assert_eq!(val("--max-redirs"), Some("0"));
        assert!(val("--max-time").unwrap().parse::<f64>().unwrap() > 599.0);
        assert_eq!(
            a[a.len() - 2..],
            ["--url", "https://dl.example.org:8443/a/b%20c.hdr?x=1"]
        );
        for flag in [
            "--location",
            "-L",
            "-o",
            "-O",
            "--remote-name",
            "-k",
            "--insecure",
            "--compressed",
            "-K",
            "--config",
            "-n",
            "--netrc",
        ] {
            assert!(!a.iter().any(|x| x == flag), "{flag}");
        }
        assert!(a.contains(&"--globoff".to_string()) && a.contains(&"--no-buffer".to_string()));
        assert!(a
            .iter()
            .any(|x| x.contains("%{remote_ip}") && x.starts_with("%{stderr}")));
    }

    #[test]
    fn curl_versions() {
        let v = |s: &str| check_curl_version(s);
        assert!(v("curl 8.7.1 (x86_64-apple-darwin26.0) libcurl/8.7.1\nRelease-Date: 2024-03-27\nProtocols: dict file http https\n").is_ok());
        assert!(v("curl 7.63.0 (x)\nProtocols: http https\n").is_ok());
        assert!(v("curl 7.55.1 (Windows)\nProtocols: http https\n")
            .unwrap_err()
            .contains("too old"));
        assert!(v("curl 8.5.0 (x)\nProtocols: http ftp\n")
            .unwrap_err()
            .contains("without https"));
        assert!(v("wget 1.21").is_err());
    }

    #[test]
    fn header_blocks() {
        let h = parse_head(b"HTTP/1.1 200 OK\r\nContent-Length: 42\r\nX: y").unwrap();
        assert_eq!((h.status, h.content_length, h.location), (200, Some(42), None));
        let h = parse_head(b"HTTP/2 302 \r\nlocation: https://cdn.example.net/x\r\ncontent-length: 0").unwrap();
        assert_eq!(h.location.as_deref(), Some("https://cdn.example.net/x"));
        assert!(parse_head(b"HTTP/2 200\ncontent-length: 5\ncontent-length: 5").is_ok());
        for bad in [
            &b"garbage"[..],
            b"HTTP/1.1 20 OK",
            b"HTTP/1.1 999 X",
            b"HTTP/1.1 200 OK\r\ncontent-length: -1",
            b"HTTP/1.1 200 OK\r\ncontent-length: 5\r\ncontent-length: 6",
            b"HTTP/1.1 200 OK\r\ncontent-length: 1e3",
            b"HTTP/1.1 302 Found\r\nlocation: /a\r\nlocation: /b",
        ] {
            assert_eq!(
                parse_head(bad).unwrap_err().code,
                "bad_response",
                "{}",
                String::from_utf8_lossy(bad)
            );
        }
        assert_eq!(
            parse_done("curl: (6) x\nnbfetch-done 200 1234 2606:4700::1\n").unwrap(),
            Done {
                status: 200,
                size: 1234,
                ip: Some("2606:4700::1".parse().unwrap())
            }
        );
        assert_eq!(parse_done("nbfetch-done 000 0 \n").unwrap().ip, None);
        assert!(parse_done("nothing").is_none());
    }

    #[test]
    fn a_plain_200_is_saved() {
        let mut f = Fake {
            code: Some(0),
            stderr: done(HDR.len()),
            ..Fake::default()
        };
        let (r, sink) = run(
            once(&ok_response(HDR)),
            &mut f,
            Kind::Hdri,
            &limits(1 << 20, 5000, 10_000),
        );
        assert!(matches!(r, Ok(HopEnd::Body(Body { bytes })) if bytes == HDR.len() as u64));
        assert_eq!(sink, HDR);
        // Interim responses are skipped; headers split across reads are fine.
        let mut resp = b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 103 Early Hints\r\nLink: </a>\r\n\r\n".to_vec();
        resp.extend(ok_response(HDR));
        let steps = resp.chunks(7).map(|c| (0, c.to_vec())).collect();
        let (r, sink) = run(
            Script { steps, endless: None },
            &mut f,
            Kind::Hdri,
            &limits(1 << 20, 5000, 10_000),
        );
        assert!(r.is_ok(), "{:?}", r.err());
        assert_eq!(sink, HDR);
    }

    #[test]
    fn redirects_and_errors_stop_before_any_body() {
        let mut f = Fake::default();
        let resp = b"HTTP/2 302 \r\nlocation: https://cdn.example.net/sky.hdr\r\n\r\n<html>moved</html>";
        let (r, sink) = run(once(resp), &mut f, Kind::Hdri, &limits(1 << 20, 5000, 10_000));
        match r {
            Ok(HopEnd::Redirect { status, location }) => {
                assert_eq!(
                    (status, location.as_deref()),
                    (302, Some("https://cdn.example.net/sky.hdr"))
                )
            }
            _ => panic!("expected a redirect"),
        }
        assert!(sink.is_empty() && *f.killed.lock().unwrap());
        for (status, code) in [
            (404, "http_404"),
            (403, "http_403"),
            (500, "http_500"),
            (206, "http_206"),
        ] {
            let mut f = Fake::default();
            let resp = format!("HTTP/1.1 {status} X\r\ncontent-length: 9\r\n\r\n<html>no</html>");
            let (r, sink) = run(
                once(resp.as_bytes()),
                &mut f,
                Kind::Hdri,
                &limits(1 << 20, 5000, 10_000),
            );
            assert_eq!(r.err().unwrap().code, code);
            assert!(sink.is_empty() && *f.killed.lock().unwrap());
        }
    }

    #[test]
    fn size_cap_against_a_declared_length_and_an_endless_stream() {
        // Declared too large: refused before reading the body (which here never ends).
        let mut f = Fake::default();
        let s = Script {
            steps: vec![(0, b"HTTP/1.1 200 OK\r\nContent-Length: 2000000\r\n\r\n".to_vec())],
            endless: Some(b'x'),
        };
        let (r, sink) = run(s, &mut f, Kind::Other, &limits(1_000_000, 5000, 10_000));
        let e = r.err().unwrap();
        assert_eq!(e.code, "too_large");
        assert!(e.message.contains("Content-Length"), "{}", e.message);
        assert!(sink.is_empty() && *f.killed.lock().unwrap());
        // No length given, the body never ends: cut off at the cap, never written past it.
        let mut f = Fake::default();
        let s = Script {
            steps: vec![(0, b"HTTP/1.1 200 OK\r\n\r\n".to_vec())],
            endless: Some(b'x'),
        };
        let (r, sink) = run(s, &mut f, Kind::Other, &limits(300_000, 5000, 10_000));
        assert_eq!(r.err().unwrap().code, "too_large");
        assert!(sink.len() <= 300_000, "{}", sink.len());
        assert!(*f.killed.lock().unwrap());
        // Exactly at the cap is fine.
        let body = vec![b'x'; 1000];
        let mut f = Fake {
            code: Some(0),
            stderr: done(1000),
            ..Fake::default()
        };
        let (r, _) = run(
            once(&ok_response(&body)),
            &mut f,
            Kind::Other,
            &limits(1000, 5000, 10_000),
        );
        assert!(r.is_ok(), "{:?}", r.err());
    }

    #[test]
    fn stall_and_total_time_limits() {
        let mut f = Fake::default();
        let s = Script {
            steps: vec![(0, b"HTTP/1.1 200 OK\r\n\r\nab".to_vec()), (1500, b"cd".to_vec())],
            endless: None,
        };
        let t = Instant::now();
        let (r, _) = run(s, &mut f, Kind::Other, &limits(1000, 200, 10_000));
        let e = r.err().unwrap();
        assert_eq!(e.code, "timeout");
        assert!(e.message.contains("no data"), "{}", e.message);
        assert!(t.elapsed() < Duration::from_millis(1200) && *f.killed.lock().unwrap());
        // A trickle that never stalls still hits the whole-transfer limit.
        let mut f = Fake::default();
        let mut steps = vec![(0, b"HTTP/1.1 200 OK\r\n\r\n".to_vec())];
        steps.extend((0..40).map(|_| (50, b"z".to_vec())));
        let t = Instant::now();
        let (r, _) = run(
            Script { steps, endless: None },
            &mut f,
            Kind::Other,
            &limits(1000, 400, 500),
        );
        let e = r.err().unwrap();
        assert_eq!(e.code, "timeout");
        assert!(e.message.contains("time limit"), "{}", e.message);
        assert!(t.elapsed() < Duration::from_millis(1500));
    }

    #[test]
    fn wrong_type_is_refused_early() {
        // An HTML page instead of a texture (short: checked at the end).
        let page = b"<html><body>Sign in</body>";
        let mut f = Fake {
            code: Some(0),
            stderr: done(page.len()),
            ..Fake::default()
        };
        let (r, _) = run(
            once(&ok_response(page)),
            &mut f,
            Kind::Texture,
            &limits(1 << 20, 5000, 10_000),
        );
        assert_eq!(r.err().unwrap().code, "wrong_type");
        // An executable as `other`, refused after the first 64 KiB while more is still coming.
        let mut f = Fake::default();
        let mut elf = b"HTTP/1.1 200 OK\r\n\r\n\x7fELF".to_vec();
        elf.resize(SNIFF_LEN + 200, 0);
        let s = Script {
            steps: vec![(0, elf)],
            endless: Some(0),
        };
        let (r, sink) = run(s, &mut f, Kind::Other, &limits(100 << 20, 5000, 10_000));
        assert_eq!(r.err().unwrap().code, "executable");
        assert!(sink.len() < 4 * SNIFF_LEN && *f.killed.lock().unwrap());
    }

    #[test]
    fn curl_reports_are_checked() {
        let lim = limits(1 << 20, 5000, 10_000);
        // Trailers printed after the body are cut off using curl's own byte count.
        let mut resp = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        resp.extend_from_slice(HDR);
        resp.extend_from_slice(b"x-checksum: abc\r\n\r\n");
        let mut f = Fake {
            code: Some(0),
            stderr: done(HDR.len()),
            ..Fake::default()
        };
        let (r, sink) = run(once(&resp), &mut f, Kind::Hdri, &lim);
        assert!(r.is_ok(), "{:?}", r.err());
        assert_eq!(sink, HDR);
        // No end-of-transfer line (old curl): refused.
        let mut f = Fake {
            code: Some(0),
            stderr: String::new(),
            ..Fake::default()
        };
        assert_eq!(
            run(once(&ok_response(HDR)), &mut f, Kind::Hdri, &lim)
                .0
                .err()
                .unwrap()
                .code,
            "no_curl"
        );
        // Connected somewhere else than the checked address.
        let mut f = Fake {
            code: Some(0),
            stderr: format!("{DONE_TAG} 200 {} 10.0.0.1\n", HDR.len()),
            ..Fake::default()
        };
        assert_eq!(
            run(once(&ok_response(HDR)), &mut f, Kind::Hdri, &lim)
                .0
                .err()
                .unwrap()
                .code,
            "address_mismatch"
        );
        // Shorter than declared.
        let mut short = b"HTTP/1.1 200 OK\r\nContent-Length: 999\r\n\r\n".to_vec();
        short.extend_from_slice(HDR);
        let mut f = Fake {
            code: Some(0),
            stderr: done(HDR.len()),
            ..Fake::default()
        };
        assert_eq!(
            run(once(&short), &mut f, Kind::Hdri, &lim).0.err().unwrap().code,
            "incomplete"
        );
        // curl's own failures.
        for (exit, code) in [
            (7, "offline"),
            (60, "tls"),
            (35, "tls"),
            (28, "timeout"),
            (6, "offline"),
            (56, "network"),
        ] {
            let mut f = Fake {
                code: Some(exit),
                stderr: format!("curl: ({exit}) something\n{DONE_TAG} 000 0 \n"),
                ..Fake::default()
            };
            let r = run(once(b""), &mut f, Kind::Hdri, &lim).0.err().unwrap();
            assert_eq!(r.code, code, "exit {exit}");
            assert!(r.message.contains("something"), "{}", r.message);
        }
        let mut f = Fake {
            code: Some(18),
            stderr: done(3),
            ..Fake::default()
        };
        let (r, _) = run(once(b"HTTP/1.1 200 OK\r\n\r\nabc"), &mut f, Kind::Other, &lim);
        assert_eq!(r.err().unwrap().code, "incomplete");
        // Headers that never end.
        let mut f = Fake::default();
        let s = Script {
            steps: vec![(0, b"HTTP/1.1 200 OK\r\n".to_vec())],
            endless: Some(b'h'),
        };
        assert_eq!(run(s, &mut f, Kind::Other, &lim).0.err().unwrap().code, "bad_response");
    }

    /// A stand-in for curl: a shell script that answers from files next to it, keyed by the URL's last segment.
    #[cfg(unix)]
    pub(crate) fn fake_curl(dir: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let script = r#"#!/bin/sh
if [ "$1" = "--version" ]; then printf 'curl 8.5.0 (fake)\nProtocols: http https\n'; exit 0; fi
D="$(dirname "$0")"
url=""; prev=""
for a in "$@"; do [ "$prev" = "--url" ] && url="$a"; prev="$a"; done
printf '%s\n' "$*" >> "$D/args.log"
key="${url##*/}"; key="${key%%\?*}"
cat "$D/$key.out" 2>/dev/null
[ -f "$D/$key.sleep" ] && exec sleep "$(cat "$D/$key.sleep")"
[ -f "$D/$key.flood" ] && exec cat /dev/zero
cat "$D/$key.err" >&2 2>/dev/null
exit "$(cat "$D/$key.code" 2>/dev/null || echo 0)"
"#;
        let p = dir.join("curl");
        std::fs::write(&p, script).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p
    }

    #[cfg(unix)]
    #[test]
    fn a_real_subprocess_is_streamed_killed_and_reaped() {
        let dir = super::super::save::tests::scratch("curlproc");
        let curl = fake_curl(&dir);
        let addrs: Vec<IpAddr> = vec![PUBLIC.parse().unwrap()];
        let target = dir.join("out.part");
        let mut file = std::fs::File::create(&target).unwrap();
        // Success.
        std::fs::write(dir.join("sky.hdr.out"), ok_response(HDR)).unwrap();
        std::fs::write(dir.join("sky.hdr.err"), done(HDR.len())).unwrap();
        let u = super::super::url::parse("https://dl.example.org/a/sky.hdr").unwrap();
        let r = run_hop(&curl, &u, &addrs, Kind::Hdri, &limits(1 << 20, 5000, 10_000), &mut file);
        assert!(matches!(r, Ok(HopEnd::Body(_))), "{:?}", r.err());
        assert_eq!(std::fs::read(&target).unwrap(), HDR);
        let log = std::fs::read_to_string(dir.join("args.log")).unwrap();
        assert!(
            log.starts_with("-q ") && log.contains("--connect-to ::nbfetch-pin.invalid:443"),
            "{log}"
        );
        // A stalled server: killed after the stall limit, not after its 30 s sleep.
        std::fs::write(dir.join("slow.hdr.out"), b"HTTP/1.1 200 OK\r\n\r\n#?RADIANCE\n").unwrap();
        std::fs::write(dir.join("slow.hdr.sleep"), b"30").unwrap();
        let u = super::super::url::parse("https://dl.example.org/slow.hdr").unwrap();
        let t = Instant::now();
        let r = run_hop(&curl, &u, &addrs, Kind::Hdri, &limits(1 << 20, 300, 10_000), &mut file);
        assert_eq!(r.err().unwrap().code, "timeout");
        assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
        // A flood: cut off at the cap.
        std::fs::write(dir.join("big.bin.out"), b"HTTP/1.1 200 OK\r\n\r\n").unwrap();
        std::fs::write(dir.join("big.bin.flood"), b"").unwrap();
        let u = super::super::url::parse("https://dl.example.org/big.bin").unwrap();
        let mut file = std::fs::File::create(&target).unwrap();
        let t = Instant::now();
        let r = run_hop(
            &curl,
            &u,
            &addrs,
            Kind::Other,
            &limits(2 << 20, 5000, 10_000),
            &mut file,
        );
        assert_eq!(r.err().unwrap().code, "too_large");
        assert!(std::fs::metadata(&target).unwrap().len() <= 2 << 20);
        assert!(t.elapsed() < Duration::from_secs(5));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

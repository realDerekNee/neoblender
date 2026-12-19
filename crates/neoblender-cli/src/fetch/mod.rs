//! Safe download step: the one path every network fetch goes through (`neoblender fetch`, and later
//! `polyhaven:` assets).
//!
//! A download only *saves* a file. Nothing it fetches is opened, run or imported here: the caller states what
//! kind of file it expects, the bytes must prove it, and the file lands under a plain, non-executable name in
//! the target folder, or nothing lands at all.
//!
//! The design follows angelo's file download tool (call-me-sensei-app/angelo, GPL-3.0-or-later): https only,
//! public addresses only with the checked address pinned for the connection, re-checked redirects, size and time
//! limits, the type sniffed from the bytes and checked against the kind the caller asked for, a safe name in the
//! target folder and nothing left behind on failure. Only the design was borrowed; no angelo source code was read,
//! copied or translated (see THIRD_PARTY_NOTICES.md).
//!
//! Every check lives in this module and is testable without the network. The transfer itself is driven through
//! the system `curl` as a subprocess (module `transfer`): it only ever writes to a pipe that this code reads, it is
//! told the already-checked address for the host name, and it never follows redirects itself.

mod addr;
mod cli;
mod save;
mod sha256;
mod sniff;
mod transfer;
/// The system curl, as the live view uses it to stream to a shared room.
pub(crate) use transfer::find_curl;
mod url;

pub(crate) use cli::{cmd_fetch, refusal_details, REFUSED_PREFIX};
pub use sniff::{Format, Kind};

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Largest download, and the default cap: 512 MiB. [`Options::max_bytes`] can only lower it.
pub const MAX_BYTES: u64 = 512 * 1024 * 1024;
/// Whole-transfer time limit, all redirects included.
pub const TOTAL_TIMEOUT: Duration = Duration::from_secs(600);
/// A transfer that delivers no bytes for this long is stopped.
pub const STALL_TIMEOUT: Duration = Duration::from_secs(30);
/// Redirects followed at most (the sixth is refused).
pub const MAX_REDIRECTS: usize = 5;

/// What a caller may tune. Limits can only be lowered below the defaults.
#[derive(Clone, Debug)]
pub struct Options {
    /// Name hint for the saved file (only the plain name part is used; the extension always comes from the
    /// sniffed type). Falls back to the URL's last path segment, then `download`.
    pub name: Option<String>,
    /// Size cap in bytes (at most [`MAX_BYTES`]).
    pub max_bytes: u64,
    /// Whole-transfer time limit (at most [`TOTAL_TIMEOUT`]).
    pub total_timeout: Duration,
    /// Stall limit (at most [`STALL_TIMEOUT`]).
    pub stall_timeout: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            name: None,
            max_bytes: MAX_BYTES,
            total_timeout: TOTAL_TIMEOUT,
            stall_timeout: STALL_TIMEOUT,
        }
    }
}

/// A saved download.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Downloaded {
    /// Final path, inside the target folder.
    pub path: PathBuf,
    pub bytes: u64,
    /// Lower-case hex SHA-256 of the saved bytes.
    pub sha256: String,
    /// The type sniffed from the bytes (it fits the requested [`Kind`]).
    pub format: Format,
    /// Host that served the file, after redirects.
    pub final_host: String,
    pub redirects: usize,
}

/// Why a download was refused or failed. Nothing was saved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// Stable short code: `scheme`, `url`, `url_too_long`, `userinfo`, `address_private`, `offline`, `tls`,
    /// `timeout`, `network`, `incomplete`, `bad_response`, `address_mismatch`, `http_<status>`,
    /// `redirect_not_https`, `redirect_port`, `redirect_invalid`, `too_many_redirects`, `too_large`,
    /// `wrong_type`, `executable`, `folder`, `folder_symlink`, `outside_folder`, `write`, `no_curl`,
    /// `interrupted`.
    pub code: String,
    /// What happened, for a person.
    pub message: String,
}

impl Refusal {
    pub(crate) fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Refusal {
            code: code.into(),
            message: message.into(),
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for Refusal {}

/// Download `url` into `dir` as a file of the given `kind`. See the module documentation for every check.
pub fn download(url: &str, kind: Kind, dir: &Path, opts: &Options) -> Result<Downloaded, Refusal> {
    download_with(url, kind, dir, opts, &Network::System)
}

/// Where the network comes from: the real resolver and system curl, or (tests) a fake curl program and a fixed
/// resolver, so the whole flow runs without the network.
pub(crate) enum Network {
    System,
    #[cfg(test)]
    Fake {
        curl: PathBuf,
        resolve: fn(&str) -> Vec<std::net::IpAddr>,
    },
}

pub(crate) fn download_with(
    url: &str,
    kind: Kind,
    dir: &Path,
    opts: &Options,
    net: &Network,
) -> Result<Downloaded, Refusal> {
    let started = Instant::now();
    // Everything that needs no network first.
    let original = url::parse(url)?;
    if let Some(ip) = original.host.ip() {
        addr::check_answers(&original.host.to_string(), &[ip])?;
    }
    let limits = transfer::Limits {
        max_bytes: opts.max_bytes.clamp(1, MAX_BYTES),
        stall: opts.stall_timeout.clamp(Duration::from_millis(1), STALL_TIMEOUT),
        deadline: started + opts.total_timeout.clamp(Duration::from_millis(1), TOTAL_TIMEOUT),
    };
    let plan = save::check_folder(dir)?;
    let curl = match net {
        Network::System => transfer::find_curl()?,
        #[cfg(test)]
        Network::Fake { curl, .. } => curl.clone(),
    };

    let mut folder: Option<save::Folder> = None;
    let mut current = original.clone();
    let mut redirects = 0usize;
    let (temp, body) = loop {
        let remaining = limits.deadline.saturating_duration_since(Instant::now());
        let addrs = match net {
            Network::System => addr::resolve_checked(&current.host, current.port, remaining.min(limits.stall))?,
            #[cfg(test)]
            Network::Fake { resolve, .. } => match current.host.ip() {
                Some(ip) => vec![ip],
                None => addr::check_answers(&current.host.to_string(), &resolve(&current.host.to_string()))?,
            },
        };
        let dir = match folder.as_mut() {
            Some(f) => f,
            None => folder.insert(save::create_folder(&plan)?),
        };
        let mut temp = save::TempFile::create(&dir.path)?;
        match transfer::run_hop(&curl, &current, &addrs, kind, &limits, temp.file())? {
            transfer::HopEnd::Redirect { status, location } => {
                current = url::next_hop(&original, &current, status, location.as_deref(), redirects)?;
                redirects += 1;
            }
            transfer::HopEnd::Body(body) => break (temp, body),
        }
    };
    let Some(folder) = folder else {
        return Err(Refusal::new("write", "internal: no target folder"));
    };
    // `temp` is moved in, so on any refusal it is removed before `folder` cleans up the directories it created.
    let finish = |temp: save::TempFile| -> Result<(Format, String, PathBuf), Refusal> {
        let format = sniff::classify_final(temp.path(), body.bytes, kind)?;
        let sha256 = sha256::file_hex(temp.path())
            .map_err(|e| Refusal::new("write", format!("could not read back the download: {e}")))?;
        let stem = save::choose_stem(opts.name.as_deref(), original.last_segment().as_deref());
        let path = save::place(temp, &folder.path, &stem, format.ext())?;
        Ok((format, sha256, path))
    };
    let (format, sha256, path) = finish(temp)?;
    folder.keep();
    Ok(Downloaded {
        path,
        bytes: body.bytes,
        sha256,
        format,
        final_host: current.host.to_string(),
        redirects,
    })
}

#[cfg(test)]
mod tests;

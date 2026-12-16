//! Saving: the target folder (no symlinks on the way), a hidden temporary file in it, a safe final name that
//! never overwrites, never an executable bit, and nothing left behind when anything fails.

use super::Refusal;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

const TEMP_PREFIX: &str = ".nbfetch-";
const TEMP_SUFFIX: &str = ".part";
/// Longest stem kept from a name hint (the final name stays within 100 characters).
const MAX_STEM_CHARS: usize = 80;
const MAX_STEM_BYTES: usize = 200;

fn folder_err(code: &str, msg: impl Into<String>) -> Refusal {
    Refusal::new(code, msg)
}

/// A checked target folder that may not exist yet.
#[derive(Debug)]
pub(crate) struct FolderPlan {
    /// Absolute path with no symlinks in it.
    path: PathBuf,
    /// Directories to create, outermost first.
    missing: Vec<PathBuf>,
}

/// A top-level symlink owned by root (macOS `/tmp`, `/var`, `/etc` → `/private/...`; Linux `/bin` → `usr/bin`):
/// part of the system layout, not something a user or an agent planted.
#[cfg(unix)]
fn system_link(path: &Path, meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    path.parent() == Some(Path::new("/")) && meta.uid() == 0
}

#[cfg(not(unix))]
fn system_link(_path: &Path, _meta: &std::fs::Metadata) -> bool {
    false
}

/// Check the target folder without creating anything: it (and every directory on the way to it) must not be a
/// symlink, and an existing one must be a directory. A relative path is taken from the current directory.
pub(crate) fn check_folder(dir: &Path) -> Result<FolderPlan, Refusal> {
    let absolute = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| folder_err("folder", format!("no current directory: {e}")))?
            .join(dir)
    };
    let mut cur = PathBuf::new();
    let mut missing: Vec<PathBuf> = Vec::new();
    for comp in absolute.components() {
        match comp {
            Component::Prefix(_) | Component::RootDir => cur.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !missing.is_empty() {
                    return Err(folder_err(
                        "folder",
                        format!("'..' after a folder that does not exist yet in {}", dir.display()),
                    ));
                }
                // No symlink so far, so going up lexically is going up physically.
                cur.pop();
            }
            Component::Normal(name) => {
                cur.push(name);
                if !missing.is_empty() {
                    missing.push(cur.clone());
                    continue;
                }
                match std::fs::symlink_metadata(&cur) {
                    Ok(m) if m.file_type().is_symlink() => {
                        if system_link(&cur, &m) {
                            cur = std::fs::canonicalize(&cur)
                                .map_err(|e| folder_err("folder", format!("{}: {e}", cur.display())))?;
                        } else {
                            return Err(folder_err(
                                "folder_symlink",
                                format!(
                                    "{} is a symlink; the download folder must not be or pass through one",
                                    cur.display()
                                ),
                            ));
                        }
                    }
                    Ok(m) if m.is_dir() => {}
                    Ok(_) => {
                        return Err(folder_err(
                            "folder",
                            format!("{} exists and is not a folder", cur.display()),
                        ))
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => missing.push(cur.clone()),
                    Err(e) => return Err(folder_err("folder", format!("{}: {e}", cur.display()))),
                }
            }
        }
    }
    Ok(FolderPlan { path: cur, missing })
}

/// The target folder, created if needed. Dropped without [`Folder::keep`], it removes the (empty) directories
/// it created.
#[derive(Debug)]
pub(crate) struct Folder {
    /// Canonical path.
    pub path: PathBuf,
    created: Vec<PathBuf>,
    kept: bool,
}

impl Folder {
    pub(crate) fn keep(mut self) {
        self.kept = true;
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        if !self.kept {
            for d in self.created.iter().rev() {
                let _ = std::fs::remove_dir(d);
            }
        }
    }
}

/// Create the missing directories one by one, check the result once more, and sweep stale temporary files of
/// earlier interrupted downloads.
pub(crate) fn create_folder(plan: &FolderPlan) -> Result<Folder, Refusal> {
    let mut folder = Folder {
        path: plan.path.clone(),
        created: Vec::new(),
        kept: false,
    };
    for d in &plan.missing {
        match std::fs::create_dir(d) {
            Ok(()) => folder.created.push(d.clone()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(folder_err("folder", format!("could not create {}: {e}", d.display()))),
        }
        match std::fs::symlink_metadata(d) {
            Ok(m) if m.is_dir() && !m.file_type().is_symlink() => {}
            _ => {
                return Err(folder_err(
                    "folder_symlink",
                    format!("{} changed while it was being created", d.display()),
                ))
            }
        }
    }
    let canonical =
        std::fs::canonicalize(&plan.path).map_err(|e| folder_err("folder", format!("{}: {e}", plan.path.display())))?;
    if canonical != plan.path {
        return Err(folder_err(
            "folder_symlink",
            format!(
                "{} resolves to {}; the download folder must not pass through a symlink",
                plan.path.display(),
                canonical.display()
            ),
        ));
    }
    folder.path = canonical;
    sweep_stale(&folder.path);
    Ok(folder)
}

#[cfg(unix)]
fn process_alive(pid: u32) -> bool {
    // Signal 0 only checks; EPERM means it exists but belongs to someone else.
    let r = unsafe { libc::kill(pid as libc::pid_t, 0) };
    r == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(not(unix))]
fn process_alive(_pid: u32) -> bool {
    true
}

/// `(pid)` of a name this module gives temporary files (`.nbfetch-<pid>-<hex>-<n>.part`), else `None`.
fn temp_owner(name: &str) -> Option<u32> {
    let core = name.strip_prefix(TEMP_PREFIX)?.strip_suffix(TEMP_SUFFIX)?;
    let mut parts = core.split('-');
    let pid = parts.next()?.parse().ok()?;
    let stamp = parts.next()?;
    let seq = parts.next()?;
    (parts.next().is_none()
        && !stamp.is_empty()
        && stamp.bytes().all(|c| c.is_ascii_hexdigit())
        && !seq.is_empty()
        && seq.bytes().all(|c| c.is_ascii_digit()))
    .then_some(pid)
}

/// Remove temporary files that an interrupted earlier download (killed before it could clean up) left in the
/// folder: only regular files named exactly like ours, whose process is gone or which are a day old.
fn sweep_stale(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let name = e.file_name();
        let Some(pid) = name.to_str().and_then(temp_owner) else {
            continue;
        };
        let Ok(meta) = e.path().symlink_metadata() else {
            continue;
        };
        if !meta.file_type().is_file() || pid == std::process::id() {
            continue;
        }
        let old = meta
            .modified()
            .ok()
            .and_then(|m| SystemTime::now().duration_since(m).ok())
            .is_some_and(|age| age > Duration::from_secs(24 * 3600));
        if old || !process_alive(pid) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// A hidden temporary file in the target folder, removed on drop unless it was placed.
pub(crate) struct TempFile {
    path: PathBuf,
    file: Option<File>,
}

impl TempFile {
    pub(crate) fn create(dir: &Path) -> Result<TempFile, Refusal> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..16 {
            let name = format!(
                "{TEMP_PREFIX}{}-{stamp:x}-{}{TEMP_SUFFIX}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let path = dir.join(name);
            let mut o = OpenOptions::new();
            o.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                o.mode(0o644);
            }
            match o.open(&path) {
                Ok(f) => return Ok(TempFile { path, file: Some(f) }),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(Refusal::new(
                        "write",
                        format!("could not create a file in {}: {e}", dir.display()),
                    ))
                }
            }
        }
        Err(Refusal::new("write", "could not pick a temporary file name"))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn file(&mut self) -> &mut File {
        self.file.as_mut().expect("open until placed")
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        self.file = None;
        let _ = std::fs::remove_file(&self.path);
    }
}

fn is_unsafe_char(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{00AD}'
                | '\u{061C}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{206F}'
                | '\u{FEFF}'
                | '\u{FFF9}'..='\u{FFFB}'
        )
}

fn reserved_device(stem: &str) -> bool {
    let base = stem.split('.').next().unwrap_or("").trim_end().to_ascii_uppercase();
    if matches!(
        base.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$" | "CLOCK$"
    ) {
        return true;
    }
    let mut chars = base.chars();
    let head: String = chars.by_ref().take(3).collect();
    let rest: String = chars.collect();
    (head == "COM" || head == "LPT")
        && rest.chars().count() == 1
        && rest
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '\u{00B9}' | '\u{00B2}' | '\u{00B3}'))
}

/// One plain file stem from a hint, or `None` if nothing safe is left. Folders, the extension (it comes from
/// the sniffed type), control / bidi / invisible / separator characters and characters Windows forbids are
/// removed; hidden names and reserved device names (CON, NUL, COM1 ...) are rejected; the result has at most 80
/// characters.
pub(crate) fn clean_stem(hint: &str) -> Option<String> {
    let last = hint.rsplit(['/', '\\']).find(|s| !s.trim().is_empty())?;
    let mut s = String::with_capacity(last.len());
    for c in last.chars() {
        let c = if c.is_whitespace() {
            ' '
        } else if is_unsafe_char(c) {
            continue;
        } else if matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*') {
            '_'
        } else {
            c
        };
        if c == ' ' && s.ends_with(' ') {
            continue;
        }
        s.push(c);
    }
    if let Some(dot) = s.rfind('.') {
        let ext = &s[dot + 1..];
        if dot > 0 && (1..=8).contains(&ext.len()) && ext.bytes().all(|c| c.is_ascii_alphanumeric()) {
            s.truncate(dot);
        }
    }
    let trim = |s: &str| {
        s.trim_start_matches(['.', ' ', '-'])
            .trim_end_matches(['.', ' '])
            .to_string()
    };
    let mut s = trim(&s);
    if s.chars().count() > MAX_STEM_CHARS || s.len() > MAX_STEM_BYTES {
        let mut cut = String::new();
        for c in s.chars() {
            if cut.chars().count() == MAX_STEM_CHARS || cut.len() + c.len_utf8() > MAX_STEM_BYTES {
                break;
            }
            cut.push(c);
        }
        s = trim(&cut);
    }
    if s.is_empty() || reserved_device(&s) {
        return None;
    }
    Some(s)
}

/// The caller's name, else the URL's last path segment, else `download`.
pub(crate) fn choose_stem(caller: Option<&str>, url_last: Option<&str>) -> String {
    caller
        .and_then(clean_stem)
        .or_else(|| url_last.and_then(clean_stem))
        .unwrap_or_else(|| "download".to_string())
}

fn candidate(stem: &str, n: u32, ext: &str) -> String {
    if n == 1 {
        format!("{stem}.{ext}")
    } else {
        format!("{stem} ({n}).{ext}")
    }
}

/// Place the finished temporary file as `stem.ext` in `dir`, or `stem (2).ext`, `stem (3).ext` ... if taken.
/// Never overwrites: a hard link (or an exclusive create) claims the name atomically.
pub(crate) fn place(mut temp: TempFile, dir: &Path, stem: &str, ext: &str) -> Result<PathBuf, Refusal> {
    let write_err = |e: io::Error| Refusal::new("write", format!("could not save into {}: {e}", dir.display()));
    if let Some(f) = temp.file.take() {
        f.sync_all().map_err(write_err)?;
    }
    for n in 1..=999u32 {
        let name = candidate(stem, n, ext);
        let path = dir.join(&name);
        match std::fs::hard_link(&temp.path, &path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            // No hard links here (FAT, some network file systems): claim the name exclusively, then move the
            // temporary file onto the claimed (empty, ours) entry.
            Err(_) => match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(claim) => {
                    drop(claim);
                    if let Err(e) = std::fs::rename(&temp.path, &path) {
                        let _ = std::fs::remove_file(&path);
                        return Err(write_err(e));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(write_err(e)),
            },
        }
        // `temp` is dropped below, removing its name (a no-op after a rename).
        drop(temp);
        return finish(&path, dir);
    }
    Err(Refusal::new(
        "write",
        format!(
            "{stem}.{ext} and 998 numbered variants already exist in {}",
            dir.display()
        ),
    ))
}

/// The placed file must be a regular file inside `dir` and must not be executable.
fn finish(path: &Path, dir: &Path) -> Result<PathBuf, Refusal> {
    let outside = |why: String| {
        let _ = std::fs::remove_file(path);
        Refusal::new("outside_folder", why)
    };
    let meta = std::fs::symlink_metadata(path).map_err(|e| outside(format!("{}: {e}", path.display())))?;
    if !meta.file_type().is_file() {
        return Err(outside(format!("{} is not a regular file", path.display())));
    }
    let real = std::fs::canonicalize(path).map_err(|e| outside(format!("{}: {e}", path.display())))?;
    if real.parent() != Some(dir) {
        return Err(outside(format!(
            "{} resolves outside the download folder {}",
            real.display(),
            dir.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode();
        if mode & 0o111 != 0 {
            std::fs::set_permissions(&real, std::fs::Permissions::from_mode(mode & !0o111))
                .map_err(|e| Refusal::new("write", format!("could not clear the executable bit: {e}")))?;
        }
    }
    Ok(real)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "nbfetch-test-{tag}-{}-{:x}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::canonicalize(&d).unwrap()
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    }

    #[test]
    fn names_are_cleaned_to_one_plain_stem() {
        let c = |s: &str| clean_stem(s);
        assert_eq!(c("studio_small_09_1k.hdr").as_deref(), Some("studio_small_09_1k"));
        assert_eq!(c("../../etc/passwd").as_deref(), Some("passwd"));
        assert_eq!(c("..\\..\\Windows\\System32\\evil.dll").as_deref(), Some("evil"));
        assert_eq!(c("folder/").as_deref(), Some("folder"));
        assert_eq!(c(".bashrc").as_deref(), Some("bashrc"));
        assert_eq!(c("...hidden.png").as_deref(), Some("hidden"));
        assert_eq!(c("..").as_deref(), None);
        assert_eq!(c("   ").as_deref(), None);
        assert_eq!(c("--rm -rf.png").as_deref(), Some("rm -rf"));
        assert_eq!(c("a<b>c:d\"e|f?g*h.jpg").as_deref(), Some("a_b_c_d_e_f_g_h"));
        assert_eq!(
            c("tab\there  and\u{3000}wide.png").as_deref(),
            Some("tab here and wide")
        );
        assert_eq!(c("trailing. . .").as_deref(), Some("trailing"));
        assert_eq!(c("photo.exe.png").as_deref(), Some("photo.exe"));
        assert_eq!(c("archive.tar.gz").as_deref(), Some("archive.tar"));
        assert_eq!(c("v1.0 final").as_deref(), Some("v1.0 final"));
        // Control, bidi and invisible characters disappear (the classic "gpj.exe" right-to-left override).
        assert_eq!(c("evil\u{202E}gpj.exe").as_deref(), Some("evilgpj"));
        assert_eq!(
            c("a\u{0000}b\u{001b}[31mc\u{007f}d\u{0085}e").as_deref(),
            Some("ab[31mcd e")
        );
        assert_eq!(
            c("zero\u{200B}width\u{FEFF}\u{2066}x\u{2069}").as_deref(),
            Some("zerowidthx")
        );
        assert_eq!(c("line\u{2028}sep\u{2029}x").as_deref(), Some("line sep x"));
        assert_eq!(c("\u{202E}\u{200F}"), None);
        // Reserved device names.
        for r in [
            "CON",
            "con.png",
            "Nul",
            "PRN.txt",
            "aux",
            "COM1",
            "com9.jpg",
            "LPT1",
            "lpt\u{00B9}",
            "CONIN$",
            "con .x",
        ] {
            assert_eq!(c(r), None, "{r}");
        }
        for ok in ["CONSOLE", "COM10", "LPT", "nul_texture", "auxiliary"] {
            assert!(c(ok).is_some(), "{ok}");
        }
        // Long names: at most 80 characters and 200 bytes, cut on a character boundary.
        let long = "x".repeat(300);
        assert_eq!(c(&long).unwrap().chars().count(), 80);
        let wide = "\u{6f22}".repeat(100); // 3 bytes each
        let w = c(&wide).unwrap();
        assert!(w.chars().count() <= 80 && w.len() <= 200, "{}", w.len());
        let emoji = "\u{1F600}".repeat(90); // 4 bytes each
        assert!(c(&emoji).unwrap().len() <= 200);
    }

    #[test]
    fn stem_fallbacks() {
        assert_eq!(choose_stem(Some("my sky"), Some("x.hdr")), "my sky");
        assert_eq!(choose_stem(Some("CON"), Some("sky_1k.hdr")), "sky_1k");
        assert_eq!(choose_stem(Some(".."), Some("..")), "download");
        assert_eq!(choose_stem(None, None), "download");
        assert_eq!(choose_stem(None, Some("NUL")), "download");
    }

    #[test]
    fn collisions_get_numbered_and_nothing_is_overwritten() {
        let dir = scratch("collide");
        std::fs::write(dir.join("sky.hdr"), b"keep me").unwrap();
        let mut paths = Vec::new();
        for i in 0..3 {
            let mut t = TempFile::create(&dir).unwrap();
            use std::io::Write;
            t.file().write_all(format!("new {i}").as_bytes()).unwrap();
            paths.push(place(t, &dir, "sky", "hdr").unwrap());
        }
        assert_eq!(std::fs::read(dir.join("sky.hdr")).unwrap(), b"keep me");
        assert_eq!(paths[0], dir.join("sky (2).hdr"));
        assert_eq!(paths[2], dir.join("sky (4).hdr"));
        assert_eq!(std::fs::read(&paths[1]).unwrap(), b"new 1");
        assert_eq!(names(&dir), ["sky (2).hdr", "sky (3).hdr", "sky (4).hdr", "sky.hdr"]);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for p in &paths {
                assert_eq!(std::fs::metadata(p).unwrap().permissions().mode() & 0o111, 0);
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_dropped_temp_file_leaves_nothing() {
        let dir = scratch("drop");
        {
            let mut t = TempFile::create(&dir).unwrap();
            use std::io::Write;
            t.file().write_all(b"partial").unwrap();
            assert!(t.path().file_name().unwrap().to_str().unwrap().starts_with(".nbfetch-"));
            assert_eq!(names(&dir).len(), 1);
        }
        assert!(names(&dir).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn folders_are_created_and_removed_again_on_failure() {
        let base = scratch("mk");
        let target = base.join("assets").join("downloads");
        let plan = check_folder(&target).unwrap();
        assert!(!base.join("assets").exists(), "checking creates nothing");
        {
            let f = create_folder(&plan).unwrap();
            assert_eq!(f.path, target);
            assert!(target.is_dir());
        } // dropped without keep(): a failed download
        assert!(!base.join("assets").exists());
        let f = create_folder(&plan).unwrap();
        f.keep();
        assert!(target.is_dir());
        // A file in the way.
        std::fs::write(base.join("file"), b"x").unwrap();
        assert_eq!(check_folder(&base.join("file")).unwrap_err().code, "folder");
        assert_eq!(check_folder(&base.join("file").join("sub")).unwrap_err().code, "folder");
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_folders_are_refused() {
        let base = scratch("link");
        let real = base.join("real");
        std::fs::create_dir(&real).unwrap();
        std::os::unix::fs::symlink(&real, base.join("link")).unwrap();
        assert_eq!(check_folder(&base.join("link")).unwrap_err().code, "folder_symlink");
        assert_eq!(
            check_folder(&base.join("link").join("sub")).unwrap_err().code,
            "folder_symlink"
        );
        assert_eq!(
            check_folder(&base.join("link").join("..").join("real"))
                .unwrap_err()
                .code,
            "folder_symlink"
        );
        // A dangling symlink as well.
        std::os::unix::fs::symlink(base.join("nowhere"), base.join("dangling")).unwrap();
        assert_eq!(check_folder(&base.join("dangling")).unwrap_err().code, "folder_symlink");
        assert!(check_folder(&real.join("new")).is_ok());
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn system_top_level_links_are_accepted() {
        // /tmp -> private/tmp is root's, at the top level.
        let p = check_folder(Path::new("/tmp")).unwrap();
        assert_eq!(p.path, Path::new("/private/tmp"));
    }

    #[test]
    fn stale_temp_files_of_dead_processes_are_swept() {
        let dir = scratch("sweep");
        // PID 0x7fff_fff0 does not exist.
        let stale = format!("{TEMP_PREFIX}{}-abc-1{TEMP_SUFFIX}", 0x7fff_fff0u32);
        let mine = format!("{TEMP_PREFIX}{}-abc-2{TEMP_SUFFIX}", std::process::id());
        for n in [
            &stale,
            &mine,
            &".nbfetch-notours.part".to_string(),
            &"keep.png".to_string(),
        ] {
            std::fs::write(dir.join(n), b"x").unwrap();
        }
        sweep_stale(&dir);
        let left = names(&dir);
        #[cfg(unix)]
        assert!(!left.contains(&stale));
        assert!(left.contains(&mine) && left.contains(&"keep.png".to_string()));
        assert!(left.contains(&".nbfetch-notours.part".to_string()));
        assert_eq!(temp_owner(&stale), Some(0x7fff_fff0));
        assert_eq!(temp_owner(".nbfetch-12-zz-1.part"), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn placed_files_resolve_inside_the_folder() {
        let dir = scratch("inside");
        let other = scratch("elsewhere");
        std::fs::write(other.join("target.png"), b"x").unwrap();
        // A symlink planted under the final name: hard_link refuses (name taken), so the next number is used and
        // the link is untouched.
        std::os::unix::fs::symlink(other.join("target.png"), dir.join("pic.png")).unwrap();
        let mut t = TempFile::create(&dir).unwrap();
        use std::io::Write;
        t.file().write_all(b"data").unwrap();
        let p = place(t, &dir, "pic", "png").unwrap();
        assert_eq!(p, dir.join("pic (2).png"));
        assert_eq!(std::fs::read(other.join("target.png")).unwrap(), b"x");
        // finish() refuses a path that resolves elsewhere and removes the entry.
        std::os::unix::fs::symlink(other.join("target.png"), dir.join("evil.png")).unwrap();
        assert_eq!(finish(&dir.join("evil.png"), &dir).unwrap_err().code, "outside_folder");
        assert!(!dir.join("evil.png").exists() && other.join("target.png").exists());
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&other).unwrap();
    }
}

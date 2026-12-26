//! Per-user cache directory for baked tables, world maps and LUTs: see [`neoblender_ir::envvar::cache_dir`]
//! (`HB_CACHE_DIR`, else `$HOME/.cache/neoblender`, else the Windows per-user locations, else the temp directory).

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub(crate) fn neoblender_cache_dir() -> PathBuf {
    neoblender_ir::envvar::cache_dir()
}

// Only math-dependent bakes use this namespace. A CLI linked against
// libm and one linked against the OS can emit different floats on the
// same host. Keep user assets, region records and AgX lookup tables shared.
static PORTABLE_MATH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Select the disk cache for the CLI's portable libm overrides. Call
/// before the first render, including before daemon or worker warm-up.
#[doc(hidden)]
pub fn use_portable_math_cache() {
    PORTABLE_MATH.get_or_init(|| true);
}

fn table_profile(portable: bool) -> String {
    use std::env::consts::{ARCH, OS};
    let math = if portable { "libm" } else { "system" };
    format!("{OS}-{ARCH}-{math}-v1")
}

pub(crate) fn math_profile() -> String {
    table_profile(*PORTABLE_MATH.get_or_init(|| false))
}

pub(crate) fn table_dir() -> PathBuf {
    neoblender_cache_dir().join("tables").join(math_profile())
}

#[test]
fn system_and_portable_tables_have_distinct_platform_names() {
    let (native, portable) = (table_profile(false), table_profile(true));
    assert_ne!(native, portable);
    for name in [native, portable] {
        assert_eq!(Path::new(&name).components().count(), 1);
        assert!(name.contains(std::env::consts::ARCH));
        assert!(name.contains(std::env::consts::OS));
    }
}

/// Read the exact table size dictated by the renderer. A cache entry is
/// optional and an interrupted write or corrupted file triggers a rebuild.
pub(crate) fn read_table(path: &Path, parts: &mut [&mut [u8]]) -> Option<()> {
    if cfg!(target_arch = "wasm32") {
        return None;
    }
    let mut file = File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    let size = parts.iter().try_fold(4usize, |n, p| n.checked_add(p.len()))?;
    if !meta.is_file() || meta.len() != size as u64 {
        return None;
    }
    let mut checksum = crc32fast::Hasher::new();
    for part in parts {
        file.read_exact(part).ok()?;
        checksum.update(part);
    }
    let mut tag = [0u8; 4];
    file.read_exact(&mut tag).ok()?;
    (checksum.finalize() == u32::from_le_bytes(tag)).then_some(())
}

/// Publish complete checksummed tables. Two threads may bake the same
/// world at once, and other renderer processes can share this directory.
pub(crate) fn write_table(path: &Path, parts: &[&[u8]]) {
    if cfg!(target_arch = "wasm32") {
        return;
    }
    if let Some(parent) = path.parent() {
        if fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let temp = path.with_extension(format!(
        "{}-{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let Ok(mut file) = File::create_new(&temp) else { return };
    let written = (|| {
        let mut checksum = crc32fast::Hasher::new();
        for part in parts {
            file.write_all(part)?;
            checksum.update(part);
        }
        file.write_all(&checksum.finalize().to_le_bytes())
    })();
    drop(file);
    if written.is_err() || fs::rename(&temp, path).is_err() {
        let _ = fs::remove_file(temp);
    }
}

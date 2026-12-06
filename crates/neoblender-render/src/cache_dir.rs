//! Per-user cache directory for baked tables, world maps and LUTs, on every platform:
//! `HB_CACHE_DIR`, else `$HOME/.cache/neoblender` (macOS / Linux), else `%LOCALAPPDATA%\neoblender\cache`
//! or `%USERPROFILE%\.cache\neoblender` (Windows, where `HOME` is usually unset), else the system temp directory.

use std::path::PathBuf;

pub(crate) fn neoblender_cache_dir() -> PathBuf {
    if let Ok(d) = neoblender_ir::envvar::var("CACHE_DIR") {
        return PathBuf::from(d);
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".cache/neoblender");
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local).join("neoblender").join("cache");
    }
    if let Some(profile) = std::env::var_os("USERPROFILE") {
        return PathBuf::from(profile).join(".cache").join("neoblender");
    }
    std::env::temp_dir().join("neoblender-cache")
}

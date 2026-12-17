//! Environment-variable lookup with the `NB_` prefix and the legacy `HB_` prefix as a fallback.
//!
//! `envvar::var("DEVICE")` reads `NB_DEVICE`, then `HB_DEVICE`, so settings from the HyperBlend era
//! keep working after the rename to NeoBlender.

use std::env::VarError;
use std::ffi::OsString;

/// Reads `NB_<name>`, falling back to the legacy `HB_<name>`.
pub fn var(name: &str) -> Result<String, VarError> {
    std::env::var(format!("NB_{name}")).or_else(|_| std::env::var(format!("HB_{name}")))
}

/// Like [`var`], but returns the raw OS string (`None` when neither variable is set).
pub fn var_os(name: &str) -> Option<OsString> {
    std::env::var_os(format!("NB_{name}")).or_else(|| std::env::var_os(format!("HB_{name}")))
}

/// Per-user cache directory (baked tables, world maps, LUTs, embedded textures), on every platform:
/// `NB_CACHE_DIR` / `HB_CACHE_DIR`, else `$HOME/.cache/neoblender` (macOS / Linux), else
/// `%LOCALAPPDATA%\neoblender\cache` or `%USERPROFILE%\.cache\neoblender` (Windows, where `HOME` is usually
/// unset), else the system temp directory.
pub fn cache_dir() -> std::path::PathBuf {
    use std::path::PathBuf;
    if let Ok(d) = var("CACHE_DIR") {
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
    // wasm32-unknown-unknown has no file system and `temp_dir()` panics there; a relative path makes every
    // cache read and write fail quietly instead.
    if cfg!(target_family = "wasm") {
        return PathBuf::from("neoblender-cache");
    }
    std::env::temp_dir().join("neoblender-cache")
}

#[cfg(test)]
mod tests {
    #[test]
    fn legacy_prefix_falls_back() {
        std::env::set_var("HB_ENVVAR_TEST_ONLY", "1");
        assert_eq!(super::var("ENVVAR_TEST_ONLY").as_deref(), Ok("1"));
        std::env::set_var("NB_ENVVAR_TEST_ONLY", "2");
        assert_eq!(super::var("ENVVAR_TEST_ONLY").as_deref(), Ok("2"));
    }
}

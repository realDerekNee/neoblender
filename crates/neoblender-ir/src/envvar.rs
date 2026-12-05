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

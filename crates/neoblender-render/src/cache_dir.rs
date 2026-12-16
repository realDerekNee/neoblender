//! Per-user cache directory for baked tables, world maps and LUTs: see [`neoblender_ir::envvar::cache_dir`]
//! (`HB_CACHE_DIR`, else `$HOME/.cache/neoblender`, else the Windows per-user locations, else the temp directory).

use std::path::PathBuf;

pub(crate) fn neoblender_cache_dir() -> PathBuf {
    neoblender_ir::envvar::cache_dir()
}

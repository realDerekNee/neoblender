//! Publish a region PNG together with the pixels needed to undo it.
use super::prev_path;
use std::fs::{self, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

struct Staged {
    path: PathBuf,
    pending: bool,
}

impl Drop for Staged {
    fn drop(&mut self) {
        if self.pending {
            let _ = fs::remove_file(&self.path);
        }
    }
}

impl Staged {
    fn write(dest: &Path, bytes: &[u8]) -> io::Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        for _ in 0..128 {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let mut name = dest.file_name().unwrap_or_default().to_owned();
            name.push(format!(".tmp-{}-{n}", std::process::id()));
            let path = dest.with_file_name(name);
            match OpenOptions::new().create_new(true).write(true).open(&path) {
                Ok(mut file) => {
                    let tmp = Self { path, pending: true };
                    let result = file.write_all(bytes);
                    drop(file);
                    result?;
                    return Ok(tmp);
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(
            ErrorKind::AlreadyExists,
            "could not reserve a temporary image",
        ))
    }

    fn install(&mut self, dest: &Path) -> io::Result<()> {
        fs::rename(&self.path, dest)?;
        self.pending = false;
        Ok(())
    }
}

/// Write `bytes` to `path` through a unique temporary file in the same directory.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    Staged::write(path, bytes)
        .and_then(|mut file| file.install(path))
        .map_err(|e| format!("write {}: {e}", path.display()))
}

pub(super) fn write_pair(out: &Path, undo: Vec<u8>, image: impl FnOnce() -> Vec<u8>) -> Result<(), String> {
    let prev = prev_path(out);
    let fail = |e: io::Error| format!("write {}: {e}", out.display());
    let mut patch = Staged::write(&prev, &undo).map_err(fail)?;
    drop(undo);
    let mut frame = Staged::write(out, &image()).map_err(fail)?;

    // Only serialize the short rename sequence, never rendering or PNG
    // encoding. Keep the previous undo file until the final rename succeeds.
    static PUBLISH: Mutex<()> = Mutex::new(());
    let _guard = PUBLISH.lock().unwrap_or_else(|e| e.into_inner());
    let prior = match fs::symlink_metadata(&prev) {
        Ok(info) if info.is_file() => {
            let saved = Staged::write(&prev, &[]).map_err(fail)?;
            fs::rename(&prev, &saved.path).map_err(fail)?;
            Some(saved)
        }
        Ok(_) => return Err(format!("write {}: expected a regular undo file", prev.display())),
        Err(e) if e.kind() == ErrorKind::NotFound => None,
        Err(e) => return Err(fail(e)),
    };
    if let Err(e) = patch.install(&prev).and_then(|_| frame.install(out)) {
        let error = fail(e);
        if let Some(mut saved) = prior {
            if let Err(restore) = saved.install(&prev) {
                saved.pending = false;
                return Err(format!(
                    "{}. Failed to restore {} ({restore}). Previous undo retained at {}",
                    error,
                    prev.display(),
                    saved.path.display()
                ));
            }
        } else if !patch.pending {
            fs::remove_file(&prev).map_err(|cleanup| format!("{error}. Undo cleanup failed: {cleanup}"))?;
        }
        return Err(error);
    }
    Ok(())
}

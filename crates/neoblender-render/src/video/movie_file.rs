//! Write into a reserved sibling. FFmpeg can exit successfully after a
//! short input stream, so only the producer and encoder together can commit.
use std::{
    ffi::OsString,
    fs::{self, OpenOptions},
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

pub(super) struct MovieFile {
    target: PathBuf,
    part: PathBuf,
    committed: bool,
}

impl MovieFile {
    pub(super) fn new(path: &Path) -> Result<Self, String> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let fail = |error: std::io::Error| format!("prepare video {}: {error}", path.display());
        let target = match fs::symlink_metadata(path) {
            Ok(meta) => {
                // Write through existing links without replacing the link. Do
                // not turn a dangling symlink or a special file into a movie.
                let dest = if meta.is_symlink() {
                    fs::canonicalize(path).map_err(fail)?
                } else {
                    path.to_owned()
                };
                let info = fs::metadata(&dest).map_err(fail)?;
                if !info.is_file() || info.permissions().readonly() {
                    return Err(format!("video destination is not a writable file: {}", path.display()));
                }
                OpenOptions::new().write(true).open(&dest).map_err(fail)?;
                dest
            }
            Err(e) if e.kind() == ErrorKind::NotFound => path.to_owned(),
            Err(e) => return Err(fail(e)),
        };
        for _ in 0..128 {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let mut name = OsString::from(format!(".nb-video-{}-{id}.part", std::process::id()));
            // FFmpeg infers the muxer from the extension the caller chose.
            if let Some(ext) = path.extension() {
                name.push(".");
                name.push(ext);
            }
            let part = target.with_file_name(name);
            if part == target {
                continue;
            }
            match OpenOptions::new().write(true).create_new(true).open(&part) {
                Ok(file) => {
                    let output = Self {
                        target,
                        part,
                        committed: false,
                    };
                    // Preserve restrictive modes when replacing an existing movie.
                    if let Ok(metadata) = fs::metadata(&output.target) {
                        file.set_permissions(metadata.permissions()).map_err(fail)?;
                    }
                    return Ok(output);
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(fail(e)),
            }
        }
        Err(format!("could not reserve temporary video for {}", path.display()))
    }

    pub(super) fn path(&self) -> &Path {
        &self.part
    }

    pub(super) fn commit(mut self) -> Result<(), String> {
        let fail = |error: std::io::Error| format!("save video {}: {error}", self.target.display());
        if fs::metadata(&self.part).map_err(fail)?.len() == 0 {
            return Err(format!("encoder wrote an empty file for {}", self.target.display()));
        }
        fs::rename(&self.part, &self.target).map_err(fail)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for MovieFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.part);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{video::encode_rgba_video, ImageBuffer};

    fn frame() -> ImageBuffer {
        ImageBuffer {
            width: 32,
            height: 24,
            rgba: [10, 52, 98, 255].repeat(32 * 24),
        }
    }

    #[test]
    fn a_partial_render_cannot_replace_an_existing_movie() {
        let root = std::env::temp_dir().join(format!("nb-partial-movie-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let target = root.join("take.mp4");
        let check = || {
            assert_eq!(fs::read(&target).unwrap(), b"previous movie");
            assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        };
        fs::write(&target, b"previous movie").unwrap();
        let failure = [Ok(frame()), Err("scene failed".to_owned())];
        let error = encode_rgba_video(failure, 32, 24, 24., &target).unwrap_err();
        assert!(error.contains("scene failed"), "{error}");
        check();
        let mut incomplete = frame();
        incomplete.rgba.pop();
        let error = encode_rgba_video([Ok(frame()), Ok(incomplete)], 32, 24, 24., &target).unwrap_err();
        assert!(error.contains("invalid RGBA buffer at frame 1"), "{error}");
        check();
        assert!(encode_rgba_video([], 32, 24, 24., &target).is_err());
        check();
        let unsupported = root.join("bad.unknown_container");
        assert!(encode_rgba_video([Ok(frame())], 32, 24, 24., &unsupported).is_err());
        assert!(!unsupported.exists());
        check();
        assert_eq!(
            encode_rgba_video([Ok(frame()), Ok(frame())], 32, 24, 24., &target).unwrap(),
            2
        );
        assert!(fs::read(&target).unwrap().len() > 100);
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn two_staged_writers_cannot_share_scratch_space() {
        let root = std::env::temp_dir().join(format!("nb-private-video-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let target = root.join("test.gif");
        let first = MovieFile::new(&target).unwrap();
        let second = MovieFile::new(&target).unwrap();
        assert_ne!(first.path(), second.path());
        assert!(!target.exists());
        assert!(first.commit().is_err());
        assert!(!target.exists());
        fs::write(second.path(), b"complete").unwrap();
        second.commit().unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"complete");
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn preserve_file_links_and_restrictive_access() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let root = std::env::temp_dir().join(format!("nb-linked-video-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let target = root.join("movie");
        let link = root.join("alias.mp4");
        symlink("movie", &link).unwrap();
        assert!(MovieFile::new(&link).is_err());
        fs::write(&target, b"prior").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).unwrap();
        let file = MovieFile::new(&link).unwrap();
        assert_eq!(file.path().extension().unwrap(), "mp4");
        fs::write(file.path(), b"new").unwrap();
        file.commit().unwrap();
        assert!(link.is_symlink());
        assert_eq!(fs::read(&target).unwrap(), b"new");
        assert_eq!(fs::metadata(&target).unwrap().permissions().mode() & 0o777, 0o600);
        fs::set_permissions(&target, fs::Permissions::from_mode(0o400)).unwrap();
        assert!(MovieFile::new(&link).is_err());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 2);
        fs::remove_dir_all(root).unwrap();
    }
}

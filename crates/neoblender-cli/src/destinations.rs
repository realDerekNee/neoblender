//! Resolve explicit file destinations before the first export, render or
//! batch edit. A successful JSON report must describe distinct artifacts.
//! This checks the filesystem at planning time. It does not lock the paths.
use std::{
    collections::{HashMap, HashSet},
    io,
    path::{Component, Path, PathBuf},
};

#[derive(PartialEq, Eq, Hash)]
enum Key {
    #[cfg(unix)]
    File(u64, u64),
    Name(PathBuf),
}

#[cfg(unix)]
fn file_id(path: &Path) -> io::Result<Option<Key>> {
    use std::os::unix::fs::MetadataExt;
    match std::fs::metadata(path) {
        Ok(file) if file.is_dir() => Err(io::ErrorKind::IsADirectory.into()),
        Ok(file) => Ok(Some(Key::File(file.dev(), file.ino()))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

fn existing(path: &Path) -> io::Result<Option<PathBuf>> {
    match path.canonicalize() {
        Ok(real) => Ok(Some(real)),
        Err(e) if e.kind() == io::ErrorKind::NotFound && !path.is_symlink() => Ok(None),
        Err(e) => Err(e),
    }
}

fn name_key(path: PathBuf) -> Key {
    // Future names can alias on case-insensitive desktop filesystems.
    #[cfg(any(windows, target_os = "macos"))]
    let path = {
        let mut normalized = path;
        normalized.as_mut_os_string().make_ascii_lowercase();
        normalized
    };
    Key::Name(path)
}

fn key(path: &Path, parents: &mut Vec<Key>) -> io::Result<Key> {
    // A trailing separator or final dot requires a directory even when
    // Path::components or absolute() would otherwise elide it.
    let raw = path.as_os_str().as_encoded_bytes();
    if path.file_name().is_none()
        || raw.ends_with(b"/")
        || raw.ends_with(b"/.")
        || cfg!(windows) && (raw.ends_with(b"\\") || raw.ends_with(b"\\."))
    {
        return Err(io::ErrorKind::IsADirectory.into());
    }
    #[cfg(unix)]
    if let Some(id) = file_id(path)? {
        return Ok(id);
    }
    // Missing outputs may still share an existing ancestor via a symlink.
    // Resolve that ancestor first, then fold only the missing suffix.
    let absolute = std::path::absolute(path)?;
    for ancestor in absolute.ancestors() {
        let Some(mut name) = existing(ancestor)? else { continue };
        let mut check_links = false;
        let mut suffix = absolute.strip_prefix(ancestor).unwrap().components().peekable();
        if suffix.peek().is_some() && !name.is_dir() {
            return Err(io::ErrorKind::NotADirectory.into());
        }
        while let Some(part) = suffix.next() {
            match part {
                Component::ParentDir => {
                    name.pop();
                    // A missing directory followed by ".." can take us
                    // back into an existing tree containing more links.
                    check_links = true;
                }
                Component::Normal(s) => {
                    name.push(s);
                    if check_links {
                        if let Some(real) = existing(&name)? {
                            name = real;
                            if suffix.peek().is_some() && !name.is_dir() {
                                return Err(io::ErrorKind::NotADirectory.into());
                            }
                        } else {
                            check_links = false;
                        }
                    }
                }
                _ => {}
            }
            // Record missing directories even if a later ".." leaves them.
            // Creating the output may still require walking through them.
            if !check_links && suffix.peek().is_some() {
                parents.push(name_key(name.clone()));
            }
        }
        #[cfg(unix)]
        if check_links {
            if let Some(id) = file_id(&name)? {
                return Ok(id);
            }
        }
        #[cfg(not(unix))]
        if name.is_dir() {
            return Err(io::ErrorKind::IsADirectory.into());
        }
        return Ok(name_key(name));
    }
    Err(io::Error::new(io::ErrorKind::NotFound, "no existing parent directory"))
}

#[derive(Default)]
pub(super) struct Files {
    files: HashMap<Key, String>,
    directories: HashSet<Key>,
}

impl Files {
    pub fn add(&mut self, label: &str, path: &Path) -> Result<(), String> {
        let entry = format!("{label} {}", path.display());
        let mut parents = Vec::new();
        let id = key(path, &mut parents).map_err(|e| match e.kind() {
            io::ErrorKind::IsADirectory | io::ErrorKind::NotADirectory => {
                format!("path conflict: cannot use {entry} as a file ({e})")
            }
            _ => format!("{entry}: {e}"),
        })?;
        if let Some(previous) = self.files.get(&id) {
            return Err(format!(
                "path conflict: {entry} and {previous} refer to the same file. Choose distinct output paths."
            ));
        }
        for parent in &parents {
            if let Some(previous) = self.files.get(parent) {
                return Err(format!("path conflict: {entry} needs {previous} to be a directory"));
            }
        }
        self.directories.extend(parents);
        if self.directories.contains(&id) {
            return Err(format!("path conflict: {entry} is also required as a directory"));
        }
        self.files.insert(id, entry);
        Ok(())
    }

    fn export(&mut self, value: &str) -> Result<(), String> {
        let path = Path::new(value);
        self.add("--out", path)?;
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("obj")) {
            self.add("OBJ material library", &path.with_extension("mtl"))?;
        }
        Ok(())
    }
}

/// Cover the effective destinations of eval, render and bpy. Only --out
/// appends to the export list. Other options keep the last value, including
/// aliases. Skip values using the CLI parser's own list of value flags.
pub(super) fn scene(source: Option<&str>, args: &[String], ir: Option<&str>) -> Result<(), String> {
    let mut singles = std::collections::BTreeMap::new();
    let mut exports = Vec::new();
    let mut to = None;
    let mut region = false;
    let mut revert = false;
    let mut flags = args.iter().map(String::as_str);
    while let Some(flag) = flags.next() {
        if flag == "--revert" {
            revert = true;
            continue;
        }
        if flag != "--to" && !super::VALUE_FLAGS.contains(&flag) {
            continue;
        }
        let Some(value) = flags.next() else { break };
        let name = match flag {
            "--out" | "-o" => {
                exports.push(value);
                continue;
            }
            "--to" => {
                to = Some(value);
                continue;
            }
            "--region" => {
                region = true;
                continue;
            }
            "--studio" => "--render",
            "--pt" => "--pathtrace",
            "--svg" => "--draw",
            "--render" | "--pathtrace" | "--filmstrip" | "--blend" | "--cycles" | "--eevee" | "--draw" | "--mp4"
            | "--lights" | "--lightmix" | "--shots" => flag,
            _ => continue,
        };
        singles.insert(name, value);
    }
    if revert {
        singles.retain(|k, _| *k == "--pathtrace");
        exports.clear();
    }
    if exports.is_empty() && !revert {
        match to {
            Some("glb") => exports.push("capture.glb"),
            Some("blend") => exports.push("capture.blend"),
            _ => {}
        }
    }
    if ir.is_none() && exports.is_empty() && singles.is_empty() {
        return Ok(());
    }
    let mut files = Files::default();
    super::agx::protect(&mut files, super::agx::source(args)?)?;
    if let Some(path) = source {
        files.add("input", Path::new(path))?;
    }
    if let Some(path) = ir {
        files.add("--ir", Path::new(path))?;
    }
    for path in exports {
        files.export(path)?;
    }
    for (label, path) in singles {
        let out = Path::new(path);
        files.add(label, out)?;
        if (region || revert) && label == "--pathtrace" {
            files.add("region backup", &neoblender_render::region::prev_path(out))?;
        }
    }
    Ok(())
}

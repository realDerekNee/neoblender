//! Native AgX Base lookup and fast, optional cache of decoded floats.
use super::{cube, AgxLut};
use crate::cache_dir::{neoblender_cache_dir, read_table, write_table};
use std::fs::{File, Metadata};
use std::hash::{Hash, Hasher};
use std::io::Read;
use std::path::{Path, PathBuf};

fn candidate_lut_paths() -> Vec<PathBuf> {
    let mut v = Vec::new();
    let rel = "datafiles/colormanagement/luts/AgX_Base_sRGB.cube";
    let mut roots: Vec<PathBuf> = Vec::new();
    for app in [
        "/Applications",
        "/Applications/Blender",
        &format!("{}/Applications", std::env::var("HOME").unwrap_or_default()),
    ] {
        if let Ok(rd) = std::fs::read_dir(app) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if name.starts_with("Blender") && name.ends_with(".app") {
                    roots.push(e.path().join("Contents/Resources"));
                }
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        // <repo>/target/release/neoblender -> <repo>/.venv-bpy/lib/python3.*/site-packages/bpy
        for anc in exe.ancestors().skip(1).take(4) {
            let lib = anc.join(".venv-bpy/lib");
            if let Ok(rd) = std::fs::read_dir(&lib) {
                for e in rd.flatten() {
                    roots.push(e.path().join("site-packages/bpy"));
                }
            }
        }
    }
    for linux in ["/usr/share/blender", "/opt/blender"] {
        roots.push(PathBuf::from(linux));
    }
    // Windows installs: C:\Program Files\Blender Foundation\Blender 5.x\<version>\datafiles
    for var in ["ProgramFiles", "ProgramW6432"] {
        if let Some(pf) = std::env::var_os(var) {
            if let Ok(rd) = std::fs::read_dir(Path::new(&pf).join("Blender Foundation")) {
                roots.extend(rd.flatten().map(|e| e.path()));
            }
        }
    }
    // A Blender install the bridge is pointed at (Linux / Windows tarballs keep `<version>/datafiles` next to the
    // executable).
    for var in ["NEOBLENDER_BLENDER", "HYPERBLEND_BLENDER"] {
        if let Some(dir) = std::env::var_os(var).and_then(|b| PathBuf::from(b).parent().map(Path::to_path_buf)) {
            roots.push(dir);
        }
    }
    for r in roots {
        if let Ok(rd) = std::fs::read_dir(&r) {
            let mut vers: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.join(rel).is_file())
                .collect();
            vers.sort();
            for p in vers.into_iter().rev() {
                v.push(p.join(rel));
            }
        }
    }
    v
}

fn tag<T: Hash>(value: T) -> [u8; 8] {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut h);
    h.finish().to_le_bytes()
}

// A changed timestamp catches edits even when the original mtime is
// restored. On coarse filesystems hash the actual input instead.
#[cfg(unix)]
fn version(m: &Metadata) -> Option<[u8; 8]> {
    use std::os::unix::fs::MetadataExt;
    (m.is_file() && m.ctime_nsec() % 1_000_000 != 0).then(|| {
        tag((
            "agx-file",
            m.dev(),
            m.ino(),
            m.len(),
            m.mtime(),
            m.mtime_nsec(),
            m.ctime(),
            m.ctime_nsec(),
        ))
    })
}

#[cfg(not(unix))]
fn version(_: &Metadata) -> Option<[u8; 8]> {
    None
}

fn from_cache(path: &Path, expected: [u8; 8]) -> Option<AgxLut> {
    let len = std::fs::metadata(path).ok()?.len();
    // File version, RGB triples, CRC. Use the length to bound allocation
    // before trusting any bytes from the cache.
    let n = (2..=cube::MAX_EDGE).find(|&n| (8 + 12 * n * n * n + 4) as u64 == len)?;
    let mut stored = [0; 8];
    let mut data = Vec::<[f32; 3]>::new();
    data.try_reserve_exact(n * n * n).ok()?;
    data.resize(n * n * n, [0.; 3]);
    read_table(path, &mut [&mut stored, bytemuck::cast_slice_mut(&mut data)])?;
    if stored != expected || !data.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    Some(AgxLut {
        n,
        data,
        profile: Default::default(),
    })
}

fn open_source(path: &Path) -> Result<(File, Metadata), String> {
    if !path.is_file() {
        return Err("expected a regular file".into());
    }
    let file = File::open(path).map_err(|e| e.to_string())?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > cube::MAX_BYTES as u64 {
        return Err("expected a regular .cube file up to 64 MiB".into());
    }
    Ok((file, meta))
}

fn read_source(file: File, len: u64) -> Result<String, String> {
    let mut text = String::new();
    text.try_reserve_exact(len as usize)
        .map_err(|_| "AgX source allocation failed")?;
    file.take(cube::MAX_BYTES as u64 + 1)
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    if text.len() > cube::MAX_BYTES {
        return Err("AgX table exceeds 64 MiB".into());
    }
    Ok(text)
}

fn content_id(text: &str) -> [u8; 8] {
    tag(("agx-text", text))
}

fn load_path(path: &Path, cache: &Path, installed: bool) -> Result<AgxLut, String> {
    let (file, meta) = open_source(path)?;
    // An editor can save a user-supplied table twice within a single
    // filesystem clock tick, sometimes restoring the original mtime.
    // Reserve the metadata fast path for installed application data.
    let key = if installed { version(&meta) } else { None };
    if let Some(lut) = key.and_then(|k| from_cache(cache, k)) {
        return Ok(lut);
    }
    let text = read_source(file, meta.len())?;
    let id = match key {
        Some(stamp) => stamp,
        None => {
            let digest = content_id(&text);
            if let Some(lut) = from_cache(cache, digest) {
                return Ok(lut);
            }
            digest
        }
    };
    let lut = cube::parse(&text)?;
    // A custom path can itself name the cache, including through a
    // symlink. Atomic replacement must never change the supplied source.
    if installed || !cache.exists() || path.canonicalize().ok() != cache.canonicalize().ok() {
        write_table(cache, &[&id, bytemuck::cast_slice(&lut.data)]);
    }
    Ok(lut)
}

fn cache(name: &str) -> PathBuf {
    let endian = if cfg!(target_endian = "little") { "le" } else { "be" };
    neoblender_cache_dir().join(format!("agx_{name}_v2_{endian}.bin"))
}

/// Initialize a one-shot CLI's display transform before any renderer
/// starts. An explicit command-line option is strict, even when another
/// table or the analytic fit was configured in the environment.
pub fn init_agx_file(path: &Path) -> Result<(), String> {
    let lut = load_path(path, &cache("custom"), false)?;
    super::LUT
        .set(Some(lut))
        .map_err(|_| "AgX was already initialized".into())
}

pub(super) fn load() -> Option<AgxLut> {
    if neoblender_ir::envvar::var_os("AGX_ANALYTIC").is_some() {
        return None;
    }
    if let Some(path) = neoblender_ir::envvar::var_os("AGX_LUT").map(PathBuf::from) {
        return match load_path(&path, &cache("custom"), false) {
            Ok(lut) => Some(lut),
            Err(error) => {
                eprintln!(
                    "nb: cannot load AgX LUT {} ({error}), using analytic AgX",
                    path.display()
                );
                None
            }
        };
    }
    let cache = cache("base_srgb");
    candidate_lut_paths()
        .into_iter()
        .find_map(|path| load_path(&path, &cache, true).ok())
}

#[cfg(unix)]
/// The daemon freezes a table at warm-up. Decline a warm render if the
/// source changed or an explicit override cannot be identified reliably.
#[doc(hidden)]
pub fn agx_daemon_stamp() -> Option<u64> {
    if neoblender_ir::envvar::var_os("AGX_ANALYTIC").is_some() {
        return Some(0);
    }
    let Some(path) = neoblender_ir::envvar::var_os("AGX_LUT") else {
        return Some(0);
    };
    let p = Path::new(&path);
    if !p.is_absolute() {
        return None;
    }
    let (file, meta) = open_source(p).ok()?;
    let text = read_source(file, meta.len()).ok()?;
    Some(u64::from_le_bytes(content_id(&text)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    #[test]
    fn cache_checks_source_and_payload_even_when_sizes_match() {
        let dir = std::env::temp_dir().join(format!("nb-agx-tables-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let a = dir.join("a.cube");
        let b = dir.join("b.cube");
        let cache = dir.join("custom.bin");
        let write = |path: &Path, color: &str| {
            fs::write(path, format!("LUT_3D_SIZE 2\n{}", format!("{color}\n").repeat(8))).unwrap();
        };
        let first = |path: &Path| load_path(path, &cache, false).unwrap().data[0];
        write(&a, "1 0 0");
        write(&b, "0 0 1");
        assert_eq!(first(&a), [1., 0., 0.]);
        assert_eq!(first(&b), [0., 0., 1.]);
        // A user can give the cache path itself as a source.
        let source = fs::read(&a).unwrap();
        assert_eq!(load_path(&a, &a, false).unwrap().data[0], [1., 0., 0.]);
        assert_eq!(fs::read(&a).unwrap(), source);
        let stamp = fs::metadata(&b).unwrap().modified().unwrap();
        write(&b, "0 1 0");
        File::options()
            .write(true)
            .open(&b)
            .unwrap()
            .set_modified(stamp)
            .unwrap();
        assert_eq!(first(&b), [0., 1., 0.]);
        let good = fs::read(&cache).unwrap();
        let mut damaged = good.clone();
        damaged[9] ^= 0x20;
        fs::write(&cache, &damaged).unwrap();
        assert_eq!(first(&b), [0., 1., 0.]);
        assert_eq!(fs::read(&cache).unwrap(), good);
        fs::write(&cache, &good[..good.len() - 1]).unwrap();
        assert_eq!(first(&b), [0., 1., 0.]);
        write(&b, "NaN 0 0");
        assert!(load_path(&b, &cache, false).is_err());
        assert_eq!(first(&a), [1., 0., 0.]);
        fs::remove_dir_all(dir).unwrap();
    }
}

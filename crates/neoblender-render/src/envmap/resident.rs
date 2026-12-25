//! The last source image and its sampling table for stills and progressive views.
//! Brightness and HDR rotation affect the lookup, never the baked image.

use super::{
    decode_hdr, registered_hdr, report_missing_hdr, EnvMap, EnvPreset, Environment, HdrImage, DEFAULT_ENV_H,
    DEFAULT_ENV_W,
};
use std::fs::File;
use std::io::Read;
use std::sync::{Arc, Mutex, Weak};

#[derive(PartialEq)]
enum Source {
    Preset(EnvPreset),
    Sky(neoblender_ir::Sky),
    Solid([u32; 3]),
    Registered(Registration),
    #[cfg(unix)]
    File {
        device: u64,
        inode: u64,
        size: u64,
        modified: (i64, i64),
        changed: (i64, i64),
    },
    Encoded(Arc<Vec<u8>>),
}

// Every register_hdr call publishes a new allocation. A Weak handle keeps
// its identity unambiguous without retaining the old pixels on replacement.
struct Registration(Weak<HdrImage>);
impl PartialEq for Registration {
    fn eq(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
    }
}

#[cfg(unix)]
fn version(file: &File) -> Option<Source> {
    use std::os::unix::fs::MetadataExt;
    let m = file.metadata().ok()?;
    // Use the opened file, including inode replacement and the change time
    // (independent of a user restoring the modification time after an edit).
    // With coarse timestamps compare the actual encoded data instead.
    if !m.is_file() || m.ctime_nsec() % 1_000_000 == 0 {
        return None;
    }
    Some(Source::File {
        device: m.dev(),
        inode: m.ino(),
        size: m.len(),
        modified: (m.mtime(), m.mtime_nsec()),
        changed: (m.ctime(), m.ctime_nsec()),
    })
}

#[cfg(not(unix))]
fn version(_: &File) -> Option<Source> {
    None
}

#[derive(Default)]
struct WorldCache(Mutex<Option<(Source, Arc<EnvMap>)>>);

impl WorldCache {
    fn lookup(&self, source: &Source, env: &Environment, rotation: f32) -> Option<Arc<EnvMap>> {
        let strength = env.strength.max(0.);
        let mut entry = self.0.lock().ok()?;
        let (key, map) = entry.as_mut()?;
        if key != source {
            return None;
        }
        if map.strength.to_bits() == strength.to_bits() && map.rotation_turns.to_bits() == rotation.to_bits() {
            return Some(map.clone());
        }
        if let Some(unique) = Arc::get_mut(map) {
            unique.strength = strength;
            unique.rotation_turns = rotation;
            return Some(map.clone());
        }

        // A progressive view or another render still references the old
        // settings. Copy outside the lock and leave that snapshot intact.
        let old = map.clone();
        drop(entry);
        let mut copy = (*old).clone();
        copy.strength = strength;
        copy.rotation_turns = rotation;
        let copy = Arc::new(copy);
        if let Ok(mut entry) = self.0.lock() {
            if let Some((_, current)) = entry.as_mut() {
                if Arc::ptr_eq(current, &old) {
                    *current = copy.clone();
                }
            }
        }
        Some(copy)
    }

    fn publish(&self, source: Source, map: EnvMap) -> Arc<EnvMap> {
        let map = Arc::new(map);
        if let Ok(mut entry) = self.0.lock() {
            *entry = Some((source, map.clone()));
        }
        map
    }

    fn hdr(&self, env: &Environment, path: &str) -> Result<Arc<EnvMap>, String> {
        let rotation = EnvMap::rotation(env.hdri_rotation_deg);
        if let Some(image) = registered_hdr(path) {
            let key = Source::Registered(Registration(Arc::downgrade(&image)));
            return Ok(self
                .lookup(&key, env, rotation)
                .unwrap_or_else(|| self.publish(key, EnvMap::from_hdr(env, (*image).clone()))));
        }

        if cfg!(all(target_arch = "wasm32", target_os = "unknown")) {
            return Err("no registered HDR pixels".into());
        }
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let before = version(&file);
        if let Some(hit) = before.as_ref().and_then(|key| self.lookup(key, env, rotation)) {
            return Ok(hit);
        }
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        if let Some(key) = before {
            let stable = version(&file).as_ref() == Some(&key);
            let map = EnvMap::from_hdr(env, decode_hdr(&bytes)?);
            return Ok(if stable { self.publish(key, map) } else { Arc::new(map) });
        }
        // Some file systems have no reliable high-resolution change stamp.
        // Bound the extra encoded snapshot on those platforms.
        if bytes.capacity() > 64 << 20 {
            return Ok(Arc::new(EnvMap::from_hdr(env, decode_hdr(&bytes)?)));
        }
        let bytes = Arc::new(bytes);
        let key = Source::Encoded(bytes.clone());
        if let Some(hit) = self.lookup(&key, env, rotation) {
            return Ok(hit);
        }
        let map = EnvMap::from_hdr(env, decode_hdr(&bytes)?);
        Ok(self.publish(key, map))
    }

    fn get(&self, env: &Environment) -> Arc<EnvMap> {
        if let Some(p) = &env.hdri_path {
            match self.hdr(env, p) {
                Ok(map) => return map,
                Err(e) => report_missing_hdr(env, p, &e),
            }
        }
        // Raster ambient light only illuminates diffuse surfaces.
        let mut raster;
        let env = if env.raster_lighting.is_some() && env.preset == EnvPreset::Solid && env.hdri_path.is_none() {
            raster = env.clone();
            raster.bg_color = [0.; 3];
            &raster
        } else {
            env
        };
        let key = match env.preset {
            EnvPreset::Sky => Source::Sky(env.sky.clone().unwrap_or_default()),
            EnvPreset::Solid => Source::Solid(env.bg_color.map(f32::to_bits)),
            p => Source::Preset(p),
        };
        self.lookup(&key, env, 0.)
            .unwrap_or_else(|| self.publish(key, EnvMap::from_preset(env, DEFAULT_ENV_W, DEFAULT_ENV_H)))
    }
}

pub(crate) fn cached_env_map(env: &Environment) -> Arc<EnvMap> {
    static CACHE: WorldCache = WorldCache(Mutex::new(None));
    CACHE.get(env)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envmap::{register_hdr, write_hdr};

    fn hdr(path: &str) -> Environment {
        Environment {
            hdri_path: Some(path.into()),
            strength: 1.,
            ..Default::default()
        }
    }

    #[test]
    fn registered_replacement_and_live_view_are_independent() {
        let path = "test://envmap/live-sky";
        let cache = WorldCache::default();
        let mut env = hdr(path);
        register_hdr(path, 2, 1, vec![[0.25; 3], [1.; 3]]).unwrap();
        let first = cache.get(&env);
        env.camera_background = Some([0.5; 3]);
        env.fog_density = 0.2;
        assert!(Arc::ptr_eq(&first, &cache.get(&env)));
        register_hdr(path, 2, 1, vec![[4.; 3], [2.; 3]]).unwrap();
        let second = cache.get(&env);
        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(first.pixels[0], [0.25; 3]);
        assert_eq!(second.pixels[0], [4.; 3]);
        let dir = [0., 1., 0.];
        env.strength = 0.5;
        env.hdri_rotation_deg = 180.;
        let changed = cache.get(&env);
        assert_eq!(second.eval(dir), [4.; 3]);
        assert_eq!(changed.eval(dir), [1.; 3]);
        assert_eq!(changed.eval_pdf(dir), EnvMap::from_environment(&env).eval_pdf(dir));
        assert!(Arc::ptr_eq(&changed, &cache.get(&env)));

        let storage = (changed.pixels.as_ptr(), changed.alias.as_ptr());
        drop(changed);
        env.strength = 2.;
        env.hdri_rotation_deg = -270.;
        let latest = cache.get(&env);
        assert_eq!((latest.pixels.as_ptr(), latest.alias.as_ptr()), storage);
        assert_eq!(latest.eval_pdf(dir), EnvMap::from_environment(&env).eval_pdf(dir));
        assert_eq!(second.eval(dir), [4.; 3]);
    }

    #[test]
    fn file_replacement_with_preserved_size_and_time_refreshes_the_world() {
        let cache = WorldCache::default();
        let path = std::env::temp_dir().join(format!("nb-live-world-{}.hdr", std::process::id()));
        let mut env = hdr(path.to_str().unwrap());
        env.preset = EnvPreset::Solid;
        env.bg_color = [0.125; 3];
        let dir = [0., 1., 0.];
        write_hdr(&path, 8, 2, &[[1.; 3]; 16]).unwrap();
        let first = cache.get(&env);
        let meta = std::fs::metadata(&path).unwrap();
        let mtime = meta.modified().unwrap();
        assert_eq!(first.eval(dir), [1.; 3]);
        assert!(Arc::ptr_eq(&first, &cache.get(&env)));
        write_hdr(&path, 8, 2, &[[2.; 3]; 16]).unwrap();
        let f = File::options().write(true).open(&path).unwrap();
        f.set_modified(mtime).unwrap();
        assert_eq!(f.metadata().unwrap().len(), meta.len());
        drop(f);
        let edited = cache.get(&env);
        assert_eq!(edited.eval(dir), [2.; 3]);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(cache.get(&env).eval(dir), [0.125; 3]);
        env.bg_color = [0.75; 3];
        assert_eq!(cache.get(&env).eval(dir), [0.75; 3]);
        write_hdr(&path, 8, 2, &[[4.; 3]; 16]).unwrap();
        assert_eq!(cache.get(&env).eval(dir), [4.; 3]);
        assert_eq!(first.eval(dir), [1.; 3]);
        assert_eq!(edited.eval(dir), [2.; 3]);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn simultaneous_world_edits_keep_the_requested_lighting() {
        let cache = WorldCache::default();
        let path = "test://envmap/parallel-world";
        register_hdr(path, 2, 1, vec![[1.; 3], [3.; 3]]).unwrap();
        std::thread::scope(|s| {
            for i in 0..6 {
                let cache = &cache;
                s.spawn(move || {
                    let mut env = hdr(path);
                    for j in 0..32 {
                        env.strength = (i + 1) as f32;
                        env.hdri_rotation_deg = (i * 71 + j * 3) as f32;
                        let map = cache.get(&env);
                        let d = [0., -1., 0.];
                        assert_eq!(map.eval_pdf(d), EnvMap::from_environment(&env).eval_pdf(d));
                    }
                });
            }
        });
    }
}

//! Decoded RGBA assets attached to a scene by an in-memory host.
//! The scene IR records references by name. A snapshot shares immutable
//! pixels until the host replaces the binding, with no global registry.

use std::{collections::BTreeMap, sync::Arc};

/// One unpremultiplied RGBA8 image, rows top to bottom.
#[derive(Clone, Debug)]
pub struct TexturePixels {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone)]
struct Binding {
    pixels: Arc<TexturePixels>,
    fingerprint: u64,
}

type Bindings = BTreeMap<String, Binding>;

/// In-memory images for rendering and GLB export. Cloning a scene or taking
/// a snapshot does not duplicate its texture buffers. The library stays
/// outside serialized scene JSON, like a host application's virtual files.
#[derive(Clone, Default)]
pub struct SceneImages {
    bindings: Option<Arc<Bindings>>,
    bytes: usize,
}

impl std::fmt::Debug for SceneImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneImages")
            .field("count", &self.bindings.as_ref().map_or(0, |b| b.len()))
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl SceneImages {
    /// Upper bounds for a live set of decoded images. Snapshots and existing
    /// renders may retain earlier revisions of an image.
    pub const MAX_BYTES: usize = 128 << 20;
    pub const MAX_IMAGES: usize = 256;
    pub const MAX_TEXELS: u64 = 4096 * 4096;

    pub fn get(&self, name: &str) -> Option<&Arc<TexturePixels>> {
        self.bindings.as_ref()?.get(name).map(|b| &b.pixels)
    }

    pub(crate) fn fingerprint(&self, name: &str) -> Option<u64> {
        self.bindings.as_ref()?.get(name).map(|b| b.fingerprint)
    }

    /// Register or replace one image. A rejected update leaves the old pixels intact.
    pub fn insert(&mut self, name: &str, width: u32, height: u32, rgba: Vec<u8>) -> Result<(), String> {
        if name.trim().is_empty() || name.len() > 1024 || name.contains('\0') {
            return Err("image name must contain 1..1024 UTF-8 bytes and no NUL".into());
        }
        let pixels = u64::from(width) * u64::from(height);
        if pixels == 0 || pixels > Self::MAX_TEXELS {
            return Err(format!("{name}: expected 1..{} pixels", Self::MAX_TEXELS));
        }
        if rgba.len() as u64 != pixels * 4 {
            return Err(format!(
                "{name}: expected {} RGBA bytes, got {}",
                pixels * 4,
                rgba.len()
            ));
        }
        let old = self.get(name);
        if old.is_none() && self.bindings.as_ref().is_some_and(|b| b.len() >= Self::MAX_IMAGES) {
            return Err("too many scene images (limit 256)".into());
        }
        let bytes = self.bytes - old.map_or(0, |i| i.rgba.len()) + rgba.len();
        if bytes > Self::MAX_BYTES {
            return Err("scene images exceed 128 MiB of decoded pixels".into());
        }
        let rgba = rgba.into_boxed_slice().into_vec();
        let bindings = Arc::make_mut(self.bindings.get_or_insert_with(Arc::default));
        // Compute this once on publication. Observations must see replacements
        // under the same name without scanning or retaining previous RGBA slabs.
        use std::hash::{BuildHasher, Hasher};
        let mut h = foldhash::quality::FixedState::default().build_hasher();
        h.write_u32(width);
        h.write_u32(height);
        h.write(&rgba);
        bindings.insert(
            name.to_owned(),
            Binding {
                pixels: Arc::new(TexturePixels { width, height, rgba }),
                fingerprint: h.finish(),
            },
        );
        self.bytes = bytes;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolation_limits_and_copy_on_write() {
        let mut images = SceneImages::default();
        for i in 0..SceneImages::MAX_IMAGES {
            images.insert(&i.to_string(), 1, 1, vec![i as u8; 4]).unwrap();
        }
        let saved = images.clone();
        assert!(images.insert("extra", 1, 1, vec![42; 4]).is_err());
        assert!(images.insert("2", 1, 1, vec![0; 3]).is_err());
        assert!(images.insert("2", u32::MAX, u32::MAX, vec![]).is_err());
        assert!(Arc::ptr_eq(images.get("2").unwrap(), saved.get("2").unwrap()));
        images.insert("2", 2, 1, vec![7; 8]).unwrap();
        assert_eq!(images.bytes, saved.bytes + 4);
        assert_eq!(saved.get("2").unwrap().rgba, vec![2; 4]);
        assert_eq!(images.get("2").unwrap().rgba, vec![7; 8]);
        assert!(Arc::ptr_eq(images.get("1").unwrap(), saved.get("1").unwrap()));
    }
}

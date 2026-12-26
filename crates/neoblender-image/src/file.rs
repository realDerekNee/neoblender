//! Share validated image data between material evaluation and rendering.
use super::{decode_image, Image};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

// A render owns immutable pixels. A different render may reference the same
// path after an in-place edit, even with unchanged size and timestamp. Retain
// the encoded bytes for an exact check and charge both buffers to the budget.
const IMAGE_CACHE_BYTES: usize = 96 << 20;
const IMAGE_CACHE_ENTRIES: usize = 64;

struct FileImage {
    path: String,
    source: Vec<u8>,
    image: Arc<Image>,
}

impl FileImage {
    fn size(&self) -> usize {
        self.path.capacity() + self.source.capacity() + self.image.rgba.capacity()
    }
}

#[derive(Default)]
struct FileCache(VecDeque<Arc<FileImage>>);

impl FileCache {
    fn recent(&mut self, path: &str) -> Option<Arc<FileImage>> {
        let i = self.0.iter().position(|e| e.path == path)?;
        let entry = self.0.remove(i)?;
        self.0.push_back(entry.clone());
        Some(entry)
    }

    fn insert(&mut self, entry: FileImage, budget: usize) {
        self.0.retain(|e| e.path != entry.path);
        if entry.size() > budget {
            return;
        }
        let mut size = self.0.iter().map(|e| e.size()).sum::<usize>() + entry.size();
        while self.0.len() >= IMAGE_CACHE_ENTRIES || size > budget {
            size -= self.0.pop_front().unwrap().size();
        }
        self.0.push_back(Arc::new(entry));
    }
}

static IMAGES: Mutex<FileCache> = Mutex::new(FileCache(VecDeque::new()));

/// Decode the current file contents. Cache hits compare the full encoded
/// bytes so an in-place edit does not require a timestamp or size change.
pub fn load_image_file(path: &str) -> Result<Arc<Image>, String> {
    let enabled = neoblender_ir::envvar::var("TEXTURE_CACHE").as_deref() != Ok("0");
    load_file(path, enabled.then_some(&IMAGES))
}

fn load_file(path: &str, cache: Option<&Mutex<FileCache>>) -> Result<Arc<Image>, String> {
    // Never serialize file I/O, byte comparison or decoding behind the global lock.
    let source = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let cached = cache.and_then(|c| c.lock().ok()?.recent(path));
    if let Some(hit) = cached {
        if hit.source == source {
            return Ok(hit.image.clone());
        }
    }
    let image = Arc::new(decode_image(&source).map_err(|e| format!("{path}: {e}"))?);
    if let Some(mut cache) = cache.and_then(|c| c.lock().ok()) {
        cache.insert(
            FileImage {
                path: path.to_owned(),
                source,
                image: image.clone(),
            },
            IMAGE_CACHE_BYTES,
        );
    }
    Ok(image)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unchanged_files_reuse_decoded_pixels_between_renders() {
        let path = std::env::temp_dir().join(format!("nb_tex_reuse_{}.jpg", std::process::id()));
        let key = path.to_str().unwrap();
        std::fs::write(&path, include_bytes!("../../neoblender-export/testdata/solid_8x8.jpg")).unwrap();
        let cache = Mutex::new(FileCache::default());
        let previous = Arc::downgrade(&load_file(key, Some(&cache)).unwrap());
        let next = load_file(key, Some(&cache)).unwrap();
        let uncached = load_file(key, None).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(!Arc::ptr_eq(&next, &uncached));
        assert_eq!(next.rgba, uncached.rgba);
        assert!(std::sync::Weak::ptr_eq(&previous, &Arc::downgrade(&next)));
    }

    #[test]
    fn image_cache_accounts_for_both_buffers_and_evicts_the_least_recent() {
        let entry = |key: &str| FileImage {
            path: key.to_owned(),
            source: vec![0; 16],
            image: Arc::new(Image {
                width: 2,
                height: 2,
                rgba: vec![0; 16],
            }),
        };
        let mut cache = FileCache::default();
        let budget = entry("a").size() * 2;
        cache.insert(entry("a"), budget);
        cache.insert(entry("b"), budget);
        let held = cache.recent("a").unwrap();
        cache.insert(entry("c"), budget);
        assert!(cache.recent("b").is_none());
        assert!(cache.recent("a").is_some());
        cache.insert(
            FileImage {
                source: vec![0; budget],
                ..entry("a")
            },
            budget,
        );
        assert!(cache.recent("a").is_none());
        assert!(cache.recent("c").is_some());
        assert_eq!(held.image.rgba.len(), 16);
        for i in 0..IMAGE_CACHE_ENTRIES + 3 {
            cache.insert(entry(&i.to_string()), IMAGE_CACHE_BYTES);
        }
        assert_eq!(cache.0.len(), IMAGE_CACHE_ENTRIES);
        assert!(cache.recent("0").is_none());
    }
}

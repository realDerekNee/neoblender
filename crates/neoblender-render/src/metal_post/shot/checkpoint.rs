//! Short-lived, local recovery directory, scoped to one immutable scene and build.
//! The caller supplies a content ID (including external texture bytes) and a
//! private job directory. Each view can be recovered independently after a crash.
use super::Plan;
use std::{fs, io::Write, ops::Range, path::PathBuf};

pub(in crate::metal_post) fn span(n: usize, value: Option<&str>) -> Result<Range<usize>, String> {
    let Some(value) = value else { return Ok(0..n) };
    let (a, b) = value.split_once(',').ok_or("expected start,count")?;
    let first = a.parse::<usize>().map_err(|_| "invalid replay start")?;
    let count = b.parse::<usize>().map_err(|_| "invalid replay count")?;
    let end = first.checked_add(count).ok_or("overflow in replay range")?;
    if count == 0 || end > n {
        return Err("invalid replay range".into());
    }
    Ok(first..end)
}

pub(super) struct Store {
    dir: PathBuf,
    pixels: usize,
    prefix: String,
}
impl Store {
    pub fn for_job(plan: &Plan, samples: u32) -> Result<Option<Self>, String> {
        let Some(dir) = neoblender_ir::envvar::var_os("ANIM_SHOT_STORE") else {
            return Ok(None);
        };
        let id = neoblender_ir::envvar::var("ANIM_SHOT_CONTENT").map_err(|_| "a shot store needs a content digest")?;
        if id.len() != 64 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("shot content must be a SHA-256 hex digest".into());
        }
        let dir = PathBuf::from(dir);
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let sig = format!(
            "v1 {:?} {:?} {samples} {:?} {:?}",
            plan.film, plan.atlas, plan.views, plan.repairs.movers
        );
        let prefix = format!("{id}-{:08x}", crc32fast::hash(sig.as_bytes()));
        Ok(Some(Self {
            dir,
            pixels: (plan.atlas[0] * plan.atlas[1]) as usize,
            prefix,
        }))
    }
    fn name(&self, i: usize) -> PathBuf {
        self.dir.join(format!("{}-{i:02}.hdr32", self.prefix))
    }
    pub fn read(&self, i: usize) -> Option<Vec<[f32; 3]>> {
        let path = self.name(i);
        if fs::metadata(&path).ok()?.len() != (12 * self.pixels + 4) as u64 {
            return None;
        }
        let buf = fs::read(path).ok()?;
        if buf.len() != 12 * self.pixels + 4 {
            return None;
        }
        let (tag, data) = buf.split_at(4);
        if crc32fast::hash(data).to_le_bytes() != tag {
            return None;
        }
        let mut out = vec![[0.; 3]; self.pixels];
        // SAFETY: a contiguous f32 triplet has no padding, and all bit patterns are valid.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), data.len()) };
        bytes.copy_from_slice(data);
        Some(out)
    }
    pub fn write(&self, i: usize, image: &[[f32; 3]]) -> Result<(), String> {
        if image.len() != self.pixels || image.iter().flatten().any(|v| !v.is_finite()) {
            return Err(format!("invalid radiance in view {i}"));
        }
        // SAFETY: image is initialized, packed and immutable until this write returns.
        let data = unsafe { std::slice::from_raw_parts(image.as_ptr().cast::<u8>(), std::mem::size_of_val(image)) };
        let dest = self.name(i);
        let tmp = dest.with_extension(format!("{}.part", std::process::id()));
        let mut f = fs::File::create(&tmp).map_err(|e| e.to_string())?;
        f.write_all(&crc32fast::hash(data).to_le_bytes())
            .and_then(|_| f.write_all(data))
            .and_then(|_| f.flush())
            .map_err(|e| e.to_string())?;
        drop(f);
        fs::rename(tmp, dest).map_err(|e| e.to_string())
    }
}

// On a smooth dolly the mean energy of the static plate varies slowly.
// A reversal is only a reason to re-trace, never a reason to interpolate
// the suspect view or to discard a genuine view-dependent highlight.
pub(super) fn suspect(m: &[f64], i: usize) -> bool {
    if i == 0 || i + 1 >= m.len() {
        return false;
    }
    let [a, b, c] = [m[i - 1], m[i], m[i + 1]];
    let scale = (0.5 * (a + c)).abs().max(1e-4);
    (b - a) * (b - c) > 0. && (b - a).abs().min((b - c).abs()) > 0.0075 * scale
}

pub(super) fn confirm(
    first: &[[f32; 3]],
    mut render: impl FnMut() -> Result<Vec<[f32; 3]>, String>,
) -> Result<(Option<Vec<[f32; 3]>>, usize), String> {
    let second = render()?;
    if second == first {
        return Ok((None, 1));
    }
    let third = render()?;
    if third == first {
        Ok((None, 2))
    } else if third == second {
        Ok((Some(third), 2))
    } else {
        Err("non-repeatable shot view".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn smooth_dolly_validation() {
        assert!(!suspect(&[0.2, 0.3, 0.4], 1));
        assert!(!suspect(&[1., 1.002, 1.], 1));
        assert!(suspect(&[0.15356, 0.15150, 0.15438], 1));
        let a = vec![[1.; 3]];
        let b = vec![[2.; 3]];
        assert_eq!(confirm(&a, || Ok(a.clone())).unwrap(), (None, 1));
        assert_eq!(confirm(&a, || Ok(b.clone())).unwrap(), (Some(b.clone()), 2));
        let mut choices = [a.clone(), b.clone()].into_iter().rev();
        assert_eq!(confirm(&a, || Ok(choices.next().unwrap())).unwrap(), (None, 2));
        let mut value = 2.;
        assert!(confirm(&a, || {
            value += 1.;
            Ok(vec![[value; 3]])
        })
        .is_err());
    }
    #[test]
    fn replay_bounds() {
        assert_eq!(span(9, None).unwrap(), 0..9);
        assert_eq!(span(9, Some("5,4")).unwrap(), 5..9);
        for x in ["1,0", "a,b", "4,6", "0", "18446744073709551615,1"] {
            assert!(span(9, Some(x)).is_err());
        }
    }
    #[test]
    fn detect_partial_and_corrupt_views() {
        let dir = std::env::temp_dir().join(format!(
            "nb-shot-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let store = Store {
            dir,
            pixels: 2,
            prefix: "test".into(),
        };
        let data = [[0.1, 0.2, 0.3], [1., 2., 3.]];
        store.write(1, &data).unwrap();
        assert_eq!(store.read(1).unwrap(), data);
        assert!(store.read(0).is_none());
        for n in [28, 27] {
            fs::write(store.name(1), vec![0u8; n]).unwrap();
            assert!(store.read(1).is_none());
        }
        assert!(store.write(1, &[[f32::NAN; 3]; 2]).is_err());
        fs::remove_file(store.name(1)).unwrap();
        fs::remove_dir(store.dir).unwrap();
    }
}

//! Sparse path-traced regions. Coordinates are in the final film, not atlas space.
//! The moving receiver footprint (shadow, reflection, denoiser margin) is an
//! explicit shot-author decision. It is not inferred from primary visibility.
use crate::pathtracer::Window;
use crate::temporal::CameraFrame;
use neoblender_ir::{Aabb, EvaluatedFrame, Scene};

pub(super) const LIMIT: usize = 4;
#[derive(Clone, Copy)]
pub(super) struct Patch {
    pub win: Window,
    pub spp: u32,
}

#[derive(Default)]
pub(super) struct Repairs {
    pub layers: bool,
    pub aa: bool,
    pub guide: bool,
    pub movers: Vec<String>,
    pub windows: Vec<Vec<Patch>>,
}

fn numbers(text: &str) -> Result<[u32; 5], String> {
    let fields: Vec<u32> = text.split(',').filter_map(|v| v.parse().ok()).collect();
    if text.split(',').count() != 5 || fields.len() != 5 || !(1..=1024).contains(&fields[4]) {
        return Err("expected four pixel values and 1..1024 samples".into());
    }
    Ok(fields.try_into().unwrap())
}

fn patch([film_w, film_h]: [u32; 2], [x, y, w, h, spp]: [u32; 5]) -> Result<Patch, String> {
    if w < 16 || h < 16 || w > film_w || h > film_h || x > film_w - w || y > film_h - h {
        return Err("shot patch must fit in the film and be at least 16x16".into());
    }
    Ok(Patch {
        win: Window {
            x,
            y,
            w,
            h,
            film_w,
            film_h,
        },
        spp,
    })
}

fn footprint(bounds: &Aabb, camera: CameraFrame, film: [u32; 2], [l, t, r, b, spp]: [u32; 5]) -> Result<Patch, String> {
    let [w, h] = film;
    let mut lo = [w, h];
    let mut hi = [0, 0];
    if !bounds.is_valid() {
        return Err("invalid moving bounds".into());
    }
    for x in [bounds.min.x, bounds.max.x] {
        for y in [bounds.min.y, bounds.max.y] {
            for z in [bounds.min.z, bounds.max.z] {
                let p = [x, y, z];
                let d = std::array::from_fn(|i| p[i] as f32 - camera.eye[i]);
                let (u, v) = camera
                    .project_dir(d, w as f32, h as f32)
                    .ok_or("mover crosses the camera plane")?;
                for (i, q) in [u, v].into_iter().enumerate() {
                    lo[i] = lo[i].min(q.floor() as u32);
                    hi[i] = hi[i].max(q.ceil() as u32);
                }
            }
        }
    }
    // Quantise the origin to stabilise the denoiser's downsampling grid.
    let x = lo[0].saturating_sub(l) & !15;
    let y = lo[1].saturating_sub(t) & !15;
    let end = |v: u32, pad: u32, max: u32| (v.saturating_add(pad).saturating_add(15) & !15).min(max);
    patch(film, [x, y, end(hi[0], r, w) - x, end(hi[1], b, h) - y, spp])
}

fn validate_mover(scene: &Scene, frames: &[EvaluatedFrame], ids: &[String]) -> Result<(), String> {
    if ids.iter().any(|id| !scene.objects.get(id).is_some_and(|o| o.visible)) {
        return Err("unknown or invisible shot mover".into());
    }
    let first = &frames[0];
    for f in frames {
        if f.bone_world != first.bone_world
            || f.object_world.len() != first.object_world.len()
            || ids.iter().any(|id| !f.object_world.contains_key(id))
            || f.object_aabb.len() != first.object_aabb.len()
            || f.object_world
                .iter()
                .any(|(key, v)| !ids.contains(key) && first.object_world.get(key) != Some(v))
            || f.object_aabb
                .iter()
                .any(|(key, v)| !ids.contains(key) && first.object_aabb.get(key) != Some(v))
        {
            return Err("only the listed rigid shot objects may move".into());
        }
    }
    Ok(())
}

impl Repairs {
    pub fn new(scene: &Scene, frames: &[EvaluatedFrame], cams: &[CameraFrame], film: [u32; 2]) -> Result<Self, String> {
        let get = |key| neoblender_ir::envvar::var(key).unwrap_or_default();
        let mut fixed = Vec::new();
        let guide = get("ANIM_SHOT_GUIDE");
        if !guide.is_empty() {
            let spp = guide.parse::<u32>().map_err(|_| "expected guide samples")?;
            fixed.push(patch(film, [0, 0, film[0], film[1], spp])?);
        }
        let text = get("ANIM_SHOT_PATCH");
        if !text.is_empty() {
            for entry in text.split(';') {
                fixed.push(patch(film, numbers(entry)?)?);
            }
        }
        let mut windows = vec![fixed; frames.len()];
        let mut movers = Vec::new();
        let moving = get("ANIM_SHOT_MOVER");
        for item in moving.split(';').filter(|v| !v.is_empty()) {
            let (id, extent) = item
                .split_once(',')
                .ok_or("expected mover id,left,top,right,bottom,spp")?;
            if movers.iter().any(|x| x == id) {
                return Err("duplicate shot mover".into());
            }
            movers.push(id.to_owned());
            let pad = numbers(extent)?;
            for ((row, f), cam) in windows.iter_mut().zip(frames).zip(cams) {
                row.push(footprint(
                    f.object_aabb.get(id).ok_or("missing shot mover bounds")?,
                    *cam,
                    film,
                    pad,
                )?);
            }
        }
        if !movers.is_empty() {
            validate_mover(scene, frames, &movers)?;
        }
        if windows[0].len() > LIMIT {
            return Err("at most four shot patches (including mover and guide)".into());
        }
        Ok(Self {
            layers: get("ANIM_SHOT_LAYERED") == "1",
            aa: get("ANIM_SHOT_AA") == "4",
            guide: !guide.is_empty(),
            windows,
            movers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_bad_samples_overflow_and_outside_film() {
        for bad in ["1,2,32,32,0", "1,2,32,a,32,1", "3,4,8,1", "1,2,4,8,1025"] {
            assert!(numbers(bad).is_err());
        }
        assert!(patch([1920, 1080], [u32::MAX, 1, 32, 32, 1]).is_err());
        assert!(patch([1920, 1080], [1, 1, 1920, 1080, 1]).is_err());
        assert!(patch([1920, 1080], [0, 0, 1920, 1080, 64]).is_ok());
    }
    #[test]
    fn projection_covers_receiver_padding() {
        use neoblender_ir::Vec3;
        let cam = super::super::tests::cam(0.);
        let aabb = Aabb {
            min: Vec3::new(-0.2, 2., -0.12),
            max: Vec3::new(0.2, 2.1, 0.12),
        };
        let win = footprint(&aabb, cam, [1000, 600], [20, 20, 30, 150, 12]).unwrap().win;
        assert!(win.x <= 380 && win.x + win.w >= 630 && win.y <= 220 && win.y + win.h >= 510);
        assert_eq!((win.x % 16, win.y % 16), (0, 0));
    }
}

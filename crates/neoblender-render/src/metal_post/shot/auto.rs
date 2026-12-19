//! An opt-in policy independent of asset and material names. No reference pixels.
use super::{repair, CameraFrame, EvaluatedFrame, Repairs, Scene};
use repair::Patch;
use std::collections::BTreeSet;

pub(super) const STRIDE: u32 = 8;
const TILE: u32 = 64;
const PAD: u32 = 16;

pub(super) fn len(w: u32, h: u32) -> usize {
    (w.div_ceil(STRIDE) * h.div_ceil(STRIDE)) as usize
}

pub(super) fn recoverable(reason: &str) -> bool {
    [
        "kIOGPUCommandBufferCallbackErrorHang",
        "kIOGPUCommandBufferCallbackErrorInnocentVictim",
        "test rejection",
        "incomplete shot pixel",
    ]
    .iter()
    .any(|s| reason.contains(s))
}

pub(super) fn detect(frames: &[EvaluatedFrame]) -> Result<Vec<String>, String> {
    let first = frames.first().ok_or("empty shot")?;
    let mut changed = BTreeSet::new();
    for f in &frames[1..] {
        for (key, v) in &f.object_world {
            if first.object_world.get(key) != Some(v) || f.object_aabb.get(key) != first.object_aabb.get(key) {
                changed.insert(key.clone());
            }
        }
    }
    Ok(changed.into_iter().collect())
}

pub(super) fn bounds(frames: &[EvaluatedFrame], ids: &[String]) -> ([f32; 4], [f32; 4]) {
    let (mut lo, mut hi) = ([f32::MAX; 4], [f32::MIN; 4]);
    if ids.is_empty() {
        return ([0.; 4], [0.; 4]);
    }
    for f in frames {
        for id in ids {
            let b = &f.object_aabb[id];
            for (i, (a, z)) in [(b.min.x, b.max.x), (b.min.y, b.max.y), (b.min.z, b.max.z)]
                .into_iter()
                .enumerate()
            {
                let pad = 0.25 * (z - a);
                lo[i] = lo[i].min((a - pad) as f32);
                hi[i] = hi[i].max((z + pad) as f32);
            }
        }
    }
    lo[3] = 0.;
    hi[3] = 0.;
    (lo, hi)
}

pub(super) fn motion(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    cams: &[CameraFrame],
    film: [u32; 2],
    movers: Vec<String>,
) -> Result<Repairs, String> {
    let mut windows = vec![vec![]; frames.len()];
    if !movers.is_empty() {
        repair::validate_mover(scene, frames, &movers)?;
        // A GLB node can be split into many material parts. Group only equal
        // world trajectories, and keep every part in the background exclusion.
        let mut groups: Vec<Vec<&String>> = Vec::new();
        for id in &movers {
            if let Some(g) = groups
                .iter_mut()
                .find(|g| frames.iter().all(|f| f.object_world[g[0]] == f.object_world[id]))
            {
                g.push(id);
            } else {
                groups.push(vec![id]);
                if groups.len() > 4 {
                    return Err("auto supports up to four rigid groups".into());
                }
            }
        }
        for ((row, f), cam) in windows.iter_mut().zip(frames).zip(cams) {
            for group in &groups {
                let mut merged = neoblender_ir::Aabb::EMPTY;
                for id in group {
                    merged = merged.merge(f.object_aabb.get(*id).ok_or("missing rigid bounds")?);
                }
                let b = &merged;
                let rect = repair::footprint(b, *cam, film, [0, 0, 0, 0, 1])?.win;
                // Scale the contact and shadow margin with the projected footprint.
                // Allow a full reflected diameter towards the ground plus filter support.
                let diameter = rect.w.max(rect.h);
                let flank = PAD + (diameter * 3) / 10;
                let bottom = diameter * 4 / 5 + 2 * PAD;
                let spp = 12 + (diameter / 64).clamp(1, 4);
                row.push(repair::footprint(b, *cam, film, [flank, 2 * PAD, flank, bottom, spp])?);
            }
        }
    }
    Ok(Repairs {
        layers: true,
        aa: true,
        guide: false,
        movers,
        windows,
    })
}

#[derive(Clone, Copy, Debug)]
struct Rect {
    x: u32,
    y: u32,
    r: u32,
    b: u32,
}

impl Rect {
    fn cell(x: u32, y: u32, s: u32) -> Self {
        Self {
            x,
            y,
            r: x + s,
            b: y + s,
        }
    }
    fn union(self, other: Self) -> Self {
        Self {
            x: self.x.min(other.x),
            y: self.y.min(other.y),
            r: self.r.max(other.r),
            b: self.b.max(other.b),
        }
    }
    fn padded(self, [w, h]: [u32; 2], pad: u32) -> Self {
        Self {
            x: self.x.saturating_sub(pad) & !15,
            y: self.y.saturating_sub(pad) & !15,
            r: ((self.r + pad + 15) & !15).min(w),
            b: ((self.b + pad + 15) & !15).min(h),
        }
    }
    fn area(self) -> u32 {
        (self.r - self.x) * (self.b - self.y)
    }
    fn patch(self, film: [u32; 2], spp: u32) -> Result<Patch, String> {
        repair::patch(film, [self.x, self.y, self.r - self.x, self.b - self.y, spp])
    }
}

// Single-frame sensitivity analysis only. The multi-frame path always
// uses Standard. No spatial parameters or material overrides are accepted.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Budget {
    Standard,
    Surface,
    Reproject,
    Medium,
    Dense,
}
impl Budget {
    pub fn from_probe(value: Option<&str>, single: bool) -> Result<Self, String> {
        match (value, single) {
            (None, _) => Ok(Self::Standard),
            (Some("surface"), true) => Ok(Self::Surface),
            (Some("reproject"), true) => Ok(Self::Reproject),
            (Some("medium"), true) => Ok(Self::Medium),
            (Some("dense"), true) => Ok(Self::Dense),
            _ => Err("only single-frame diagnostic budgets are supported".into()),
        }
    }
}

pub(super) struct Decision {
    pub checked: bool,
    pub risk: f32,
    pub gloss: f32,
    pub coverage: f32,
}

// Each survey site represents four distinct visibility samples. Its channels
// are upper-bound radiance disagreement, specular coverage, mixed depth, and
// the signed material index of a potential remote mirror.
pub(super) fn choose(
    map: &[[f32; 4]],
    film: [u32; 2],
    windows: &mut Vec<Patch>,
    dynamic: bool,
    budget: Budget,
) -> Result<Decision, String> {
    let [w, h] = film;
    if map.len() != len(w, h) || map.iter().flatten().any(|v| !v.is_finite()) {
        return Err("invalid reflection survey".into());
    }
    let nx = w.div_ceil(STRIDE);
    let tiles_x = w.div_ceil(TILE);
    let mut cells = vec![[0f32; 3]; (tiles_x * h.div_ceil(TILE)) as usize];
    let mut mirrors = BTreeSet::new();
    let mut sums = [0.; 3];
    for (i, p) in map.iter().enumerate() {
        let x = i as u32 % nx * STRIDE;
        let y = i as u32 / nx * STRIDE;
        let c = &mut cells[((y / TILE) * tiles_x + x / TILE) as usize];
        c[0] += p[0];
        c[1] = c[1].max(p[0]);
        c[2] += 1.;
        for j in 0..3 {
            sums[j] += p[j];
        }
        if p[3] < 0. {
            mirrors.insert((-p[3]) as u32);
        }
    }
    let [risk, gloss, coverage] = sums.map(|v| v / map.len() as f32);
    // Limit remote repairs to rays that actually see the swept bounds.
    // Include a survey/filter guard, but do not redraw an entire material
    // just because one of its islands can reflect the actor.
    if dynamic && !mirrors.is_empty() {
        for id in mirrors {
            let region = map
                .iter()
                .enumerate()
                .filter(|(_, s)| -s[3] == id as f32)
                .map(|(i, _)| Rect::cell(i as u32 % nx * STRIDE, i as u32 / nx * STRIDE, STRIDE))
                .reduce(Rect::union);
            if let Some(rect) = region {
                let crop = rect.padded(film, 2 * PAD);
                if crop.area() <= w * h / 3 && windows.len() < repair::LIMIT {
                    windows.push(crop.patch(film, 16)?);
                }
            }
        }
    }
    // For matte surfaces with little disocclusion, retain the wider
    // 16-sample coverage filter instead of tracing noisy cropped edges.
    let checked = !dynamic && budget != Budget::Surface && (gloss > 0.008 || coverage > 0.01 || risk > 0.035);
    let (max_area, spp, threshold, peak_min) = match budget {
        Budget::Standard => (76, 24, 0.026, 0.24),
        Budget::Surface | Budget::Reproject => (0, 0, 1., 1.),
        Budget::Medium => (250, 40, 0.008, 0.10),
        Budget::Dense => (650, 80, 0.0001, 0.015),
    };
    if checked {
        // Reject isolated Monte Carlo outliers. Process high-risk tiles first;
        // merge neighbours only when doing so does not increase padded area.
        let mut ranked = Vec::new();
        for (i, [sum, peak, n]) in cells.into_iter().enumerate() {
            let avg = sum / n;
            if avg > threshold && peak > peak_min {
                ranked.push((
                    avg + 0.035 * peak,
                    Rect::cell(i as u32 % tiles_x * TILE, i as u32 / tiles_x * TILE, TILE),
                ));
            }
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut boxes: Vec<Rect> = vec![];
        let mut used = 0;
        let cap = (w * h / 1000) * max_area;
        for (_, tile) in ranked {
            let candidate = tile.padded(film, PAD);
            let mut extra = candidate.area();
            let mut merge = None;
            for (j, b) in boxes.iter().enumerate() {
                let change = b.union(candidate).area() - b.area();
                if change <= extra {
                    merge = Some(j);
                    extra = change;
                }
            }
            if used + extra > cap {
                continue;
            }
            if let Some(j) = merge {
                boxes[j] = boxes[j].union(candidate);
            } else if boxes.len() < repair::LIMIT {
                boxes.push(candidate);
            } else {
                continue;
            }
            used += extra;
        }
        for b in boxes {
            windows.push(b.patch(film, spp)?);
        }
    }
    if windows.len() > repair::LIMIT
        || windows.iter().map(|p| u64::from(p.win.w * p.win.h)).sum::<u64>() > u64::from(w * h) * 2
    {
        return Err("auto repair exceeds the two-film storage limit".into());
    }
    Ok(Decision {
        checked,
        risk,
        gloss,
        coverage,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selection_is_driven_by_error_and_fits_budget() {
        let f = [1920, 1080];
        let mut map = vec![[0.; 4]; len(f[0], f[1])];
        let mut w = vec![];
        assert!(!choose(&map, f, &mut w, false, Budget::Standard).unwrap().checked);
        assert!(w.is_empty());
        map.fill([0.02, 0.0, 0.005, 0.0]);
        map[0][0] = 0.6;
        assert!(!choose(&map, f, &mut w, false, Budget::Standard).unwrap().checked);
        assert!(w.is_empty());
        for p in &mut map {
            p[0] = 0.9;
        }
        assert!(choose(&map, f, &mut w, false, Budget::Standard).unwrap().checked);
        assert!(!w.is_empty() && w.len() <= repair::LIMIT);
        assert!(w.iter().map(|p| p.win.w * p.win.h).sum::<u32>() <= f[0] * f[1] * 76 / 1000);
        map[0][1] = f32::NAN;
        assert!(choose(&map, f, &mut vec![], false, Budget::Standard).is_err());
    }

    #[test]
    fn mirror_repairs_swept_rays_and_ignores_unrelated_material_islands() {
        let mut map = vec![[0.; 4]; len(640, 480)];
        map[15 * 80 + 52][3] = 2.;
        map[18 * 80 + 71][3] = 2.;
        let mut windows = vec![];
        choose(&map, [640, 480], &mut windows, true, Budget::Standard).unwrap();
        assert!(windows.is_empty());
        map[17 * 80 + 55][3] = -2.;
        map[18 * 80 + 60][3] = -2.;
        choose(&map, [640, 480], &mut windows, true, Budget::Standard).unwrap();
        assert_eq!(windows.len(), 1);
        let w = windows[0].win;
        assert!(w.x <= 440 && w.x + w.w >= 488 && w.y <= 136 && w.y + w.h >= 152);
        assert!(w.x + w.w < 568);
    }
    #[test]
    fn only_single_frames_allow_sensitivity_tests() {
        assert!(Budget::from_probe(Some("dense"), false).is_err());
        assert!(Budget::from_probe(None, false).unwrap() == Budget::Standard);
    }
    #[test]
    fn recovery_only_retries_transient_errors() {
        assert!(recoverable("kIOGPUCommandBufferCallbackErrorHang at crop"));
        assert!(!recoverable("unavailable device"));
    }
}

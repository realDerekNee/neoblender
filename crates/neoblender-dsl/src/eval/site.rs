//! Architectural surroundings. Build a normal, multi-material mesh value so
//! assignment, hidden helpers, instancing and replacement follow load()'s rules.
use super::{generation, EvalArgs, MeshPart, SceneSession, Value};
use neoblender_ir::{Mat4, Material, ProceduralTex, Quat, TriMesh, Vec3};
use neoblender_kernel::{loft_rings, make_box, make_cone};
use std::f64::consts::TAU;

mod backdrop;

type Color = [f32; 3];
const AIR: Color = [0.58, 0.68, 0.76];
const MAX_BLOCKS: usize = 4096;

fn blend(from: Color, to: Color, t: f32) -> Color {
    std::array::from_fn(|i| from[i] * (1. - t) + to[i] * t)
}

fn tint(color: Color, k: f32) -> Color {
    color.map(|v| (v * k).min(1.))
}

fn color(a: &EvalArgs, name: &str, fallback: Color) -> Result<Color, String> {
    let Some(v) = a.kw.get(name) else { return Ok(fallback) };
    let c = v.as_color(name)?;
    if c.iter().any(|x| !(0.0..=1.0).contains(x)) {
        return Err(format!("{name} requires RGB channels in 0..1"));
    }
    Ok(c)
}

// Local integer stream. No global random state or dependence on other objects.
struct Rng(u32);

impl Rng {
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b9);
        let mut x = self.0;
        x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
        x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
        x ^= x >> 16;
        lo + (hi - lo) * (x as f64 / 4294967296.)
    }
}

struct Site {
    metre: f64,
    detail: usize,
    fade: f32,
    rng: Rng,
    mesh: TriMesh,
    slots: Vec<u32>,
    materials: Vec<Material>,
}

impl SceneSession {
    pub(super) fn site(&mut self, name: &str, a: &EvalArgs) -> Result<Value, String> {
        let (pos, kw): (&[&str], &[&str]) = match name {
            "tree" | "shrub" => (&["h", "w"], &["bark"]),
            "ridge" => (&["w", "h", "depth"], &["layers"]),
            "tunnel" => (&["w", "h", "depth"], &["span", "rise", "stone"]),
            "masonry" => (&["w", "h", "depth"], &["opening", "tile", "gap"]),
            "grove" => (&["w", "h", "depth"], &["kind", "count", "layers"]),
            "paving" => (&["w", "d", "h"], &["tile", "gap", "curb", "edge"]),
            "curb" => (&["length", "w", "h"], &["step"]),
            "path" | "road" => (&["path", "w", "h"], &["curb", "edge", "step"]),
            _ => return Err(format!("unknown site primitive {name}")),
        };
        if a.pos.len() > pos.len() {
            return Err(format!("{name}() takes positional arguments ({})", pos.join(", ")));
        }
        for k in a.kw.keys() {
            if pos[..a.pos.len()].contains(&k.as_str()) {
                return Err(format!("{name}(): duplicate {k}"));
            }
            if !matches!(k.as_str(), "seed" | "detail" | "fade" | "color")
                && !pos.contains(&k.as_str())
                && !kw.contains(&k.as_str())
            {
                return Err(format!("{name}(): unknown argument {k}"));
            }
        }
        let seed = a.f64_or(99, "seed", 1.)?;
        let detail = a.f64_or(99, "detail", 1.)?;
        let fade = a.f64_or(99, "fade", 0.)?;
        if !(0.0..=u32::MAX as f64).contains(&seed) || seed.fract() != 0. {
            return Err(format!("{name}(): seed must be an unsigned 32-bit integer"));
        }
        if !(0.0..=2.).contains(&detail) || detail.fract() != 0. {
            return Err(format!("{name}(): detail must be 0, 1 or 2"));
        }
        if !(0.0..=1.).contains(&fade) {
            return Err(format!("{name}(): fade must be in 0..1"));
        }
        let mut site = Site {
            metre: 1. / self.scene.units.to_meters_scale(),
            detail: detail as usize,
            fade: fade as f32,
            rng: Rng(seed as u32),
            mesh: TriMesh::default(),
            slots: Vec::new(),
            materials: Vec::new(),
        };
        match name {
            "tree" | "shrub" => site.plant(a, name == "shrub"),
            "ridge" => site.ridge(a),
            "tunnel" => site.tunnel(a),
            "masonry" => site.masonry(a),
            "grove" => site.grove(a),
            "paving" => site.paving(a),
            _ => site.strip(a, name),
        }
        .map_err(|e| format!("{name}(): {e}"))?;
        site.mesh.compute_normals(35.);
        site.mesh.compute_box_uvs();
        let mut part = MeshPart::from_mesh(site.mesh);
        part.tags.push(name.into());
        match name {
            "tree" | "shrub" | "ridge" | "grove" => part.tags.push("backdrop".into()),
            "tunnel" | "masonry" => {}
            _ => part.tags.push("floor".into()),
        }
        // Publish only used materials. Small surfaces can use fewer stone tones.
        let mut used = vec![false; site.materials.len()];
        for &slot in &site.slots {
            used[slot as usize] = true;
        }
        let mut remap = vec![0; used.len()];
        for (i, mat) in site.materials.into_iter().enumerate() {
            if used[i] {
                remap[i] = part.parts.len() as u32;
                let id = self.insert_imported_material(name, &mat);
                part.parts.push((mat.name, id));
            }
        }
        part.material_id = part.parts[0].1.clone();
        if part.parts.len() > 1 {
            part.tri_part = site.slots.into_iter().map(|i| remap[i as usize]).collect();
        } else {
            part.parts.clear();
        }
        Ok(Value::Mesh(part))
    }
}

impl Site {
    fn length(&self, a: &EvalArgs, index: usize, field: &str, default: f64) -> Result<f64, String> {
        let v = a.f64_or(index, field, default)?;
        if !(0.0001..=1e6).contains(&(v / self.metre)) {
            return Err(format!("{field} must be a positive length between 0.1 mm and 1000 km"));
        }
        Ok(v)
    }

    fn surface(&mut self, name: &str, rgb: Color, grain_per_m: f32) -> u32 {
        let index = self.materials.len() as u32;
        let base_color = blend(rgb, AIR, self.fade);
        let mut mat = Material {
            name: name.into(),
            base_color,
            roughness: 0.84,
            ..Material::default()
        };
        if self.detail > 0 && grain_per_m > 0. {
            mat.procedural = ProceduralTex::Noise {
                scale: grain_per_m / self.metre as f32,
                detail: 2. + self.detail as f32,
                color2: blend(tint(rgb, 0.76), AIR, self.fade),
            };
            mat.bump_strength = Some(0.07 * (1. - self.fade));
        }
        self.materials.push(mat);
        index
    }

    fn add(&mut self, slot: u32, piece: &TriMesh) {
        // Leaves write raw vertices. TriMesh::merge would regenerate all
        // preceding normals and UVs on every subsequent twig. Defer both
        // attributes until the entire assembly is complete.
        let base = self.mesh.positions.len() as u32;
        self.mesh.positions.extend_from_slice(&piece.positions);
        self.mesh
            .indices
            .extend(piece.indices.iter().map(|tri| tri.map(|v| v + base)));
        self.slots.resize(self.mesh.indices.len(), slot);
    }
}

fn radial(a: f64) -> Vec3 {
    Vec3::new(a.cos(), a.sin(), 0.)
}

impl Site {
    fn branch(&mut self, bark: u32, start: Vec3, end: Vec3, base: f64, tip: f64) {
        let axis = end - start;
        // Sink each fork just into its parent to hide the end cap at the joint.
        let mut piece = make_cone(base, tip, axis.length() + base, 5 + self.detail as u32 * 2);
        let center = start.lerp(end, 0.5) - axis.normalized() * (0.5 * base);
        piece.transform(&Mat4::from_trs(center, Quat::from_to(Vec3::Z, axis), Vec3::ONE));
        self.add(bark, &piece);
    }

    // A folded, pointed leaf with a raised midrib. Closed on both sides so
    // dappled shadows and back views work without special renderer support.
    fn leaf(&mut self, slot: u32, stem: Vec3, axis: Vec3, side: Vec3) {
        let mid = stem + axis * 0.46;
        let n = axis.cross(side).normalized() * (0.065 * axis.length());
        let first = self.mesh.positions.len() as u32;
        self.mesh
            .positions
            .extend([stem, mid - side, stem + axis, mid + side, mid + n, mid - n * 0.45].map(Vec3::to_array));
        for i in 0..4 {
            let a = first + i;
            let b = first + (i + 1) % 4;
            self.mesh.indices.push([a, b, first + 4]);
            self.mesh.indices.push([b, a, first + 5]);
        }
        self.slots.resize(self.mesh.indices.len(), slot);
    }

    fn plant(&mut self, a: &EvalArgs, shrub: bool) -> Result<(), String> {
        let h = self.length(a, 0, "h", self.metre * if shrub { 0.9 } else { 5. })?;
        let w = self.length(a, 1, "w", h * if shrub { 1.5 } else { 0.7 })?;
        let green = color(
            a,
            "color",
            if shrub {
                [0.12, 0.21, 0.065]
            } else {
                [0.105, 0.18, 0.065]
            },
        )?;
        let bark = self.surface("bark", color(a, "bark", [0.105, 0.065, 0.038])?, 16.);
        let leaves = self.surface("leaves", green, 0.);
        let shade = self.surface("shade", tint(green, 0.56), 0.);
        let tips = self.surface("tips", tint(green, 1.48), 0.);
        let limbs = if shrub { 10 } else { 13 };
        let sprays = [2, 5, 6][self.detail];
        let blades = [5, 11, 14][self.detail];
        // Per limb: one bough, three forks, one twig per spray and six
        // vertices per leaf. Bounds include the root flare and leader.
        generation::rings("plant", 1, 256 + limbs * (100 + 3 * sprays * (20 + blades * 6)), 0)?;

        // Grow in a unit envelope. Keep the same main branching pattern
        // across detail levels, using a separate stream for twigs and leaves.
        let mut foliage = Rng(self.rng.0 ^ 0x65da92ab);
        let start = if shrub { 0.08 } else { 0.31 };
        let top = if shrub { 0.44 } else { 0.77 };
        let mut trunk = vec![Vec3::ZERO, Vec3::Z * (start * 0.28)];
        let twist = self.rng.range(0., TAU);
        for i in 0..limbs {
            let t = i as f64 / (limbs - 1) as f64;
            let drift = radial(twist + t * 3.6) * (0.02 + 0.048 * t);
            trunk.push(drift + Vec3::Z * (start + t * (top - start)));
        }
        let rings: Vec<_> = trunk
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let r = match i {
                    0 => 0.057,
                    1 => 0.038,
                    _ => 0.032 - (i - 2) as f64 / (limbs - 1) as f64 * 0.023,
                };
                (0..10)
                    .map(|j| (p + radial(j as f64 * TAU / 10.) * r).to_array())
                    .collect()
            })
            .collect();
        self.add(bark, &loft_rings(&rings, false));

        for (i, &base) in trunk[2..].iter().enumerate() {
            let t = i as f64 / (limbs - 1) as f64;
            let angle = twist + i as f64 * 2.4 + self.rng.range(-0.26, 0.26);
            let spread = (1. - 0.76 * t * t) * self.rng.range(0.28, 0.39);
            let rise = self.rng.range(0.08, 0.16) + if shrub { 0.03 + t * 0.23 } else { 0. };
            let elbow = base + radial(angle) * (spread * 0.54) + Vec3::Z * (rise * 0.64);
            self.branch(bark, base, elbow, 0.017 - t * 0.009, 0.0065);
            for fork in -1..=1 {
                let yaw = angle + fork as f64 * 0.83 + self.rng.range(-0.2, 0.2);
                let end = elbow
                    + radial(yaw) * (spread * self.rng.range(0.38, 0.62))
                    + Vec3::Z * (rise * 0.36 + self.rng.range(-0.05, 0.07));
                self.branch(bark, elbow, end, 0.0065, 0.003);
                for k in 0..sprays {
                    let heading = yaw + TAU * k as f64 / sprays as f64 + foliage.range(-0.35, 0.35);
                    let joint = elbow.lerp(end, foliage.range(0.52, 1.));
                    let bud =
                        joint + radial(heading) * foliage.range(0.04, 0.105) + Vec3::Z * foliage.range(-0.05, 0.105);
                    self.branch(bark, joint, bud, 0.0033, 0.0014);
                    let light = foliage.range(-0.4, 0.4) + 0.42 * t;
                    for j in 0..blades {
                        let azimuth = heading + 2.4 * j as f64 + foliage.range(-0.35, 0.35);
                        let stem = joint.lerp(bud, foliage.range(0.4, 1.));
                        let mut axis = (radial(azimuth) + Vec3::Z * foliage.range(-0.8, 1.3)).normalized()
                            * foliage.range(0.64, 1.35)
                            * [0.15, 0.085, 0.068][self.detail];
                        axis.z = axis.z.max(0.015 - stem.z);
                        let side = (Vec3::Z.cross(axis).normalized() + Vec3::Z * foliage.range(-0.55, 0.55))
                            .normalized()
                            * (axis.length() * foliage.range(0.23, 0.39));
                        let value = light + foliage.range(0., 1.);
                        let tone = if value < 0.44 {
                            shade
                        } else if value < 1.04 {
                            leaves
                        } else {
                            tips
                        };
                        self.leaf(tone, stem, axis, side);
                    }
                }
            }
        }
        let bb = self.mesh.aabb();
        let size = bb.size();
        let scale = Vec3::new(w / size.x, w / size.y, h / size.z);
        for p in &mut self.mesh.positions {
            let v = Vec3::from_array(*p) - Vec3::Z * bb.min.z;
            *p = v.mul_elem(scale).to_array();
        }
        Ok(())
    }
}

impl Site {
    // A range is one solid loft along X. The displaced crest also meanders
    // in Y, casting different light on adjacent spurs. Each band has its own
    // silhouette and becomes higher and hazier in the distance.
    fn ridge(&mut self, a: &EvalArgs) -> Result<(), String> {
        let w = self.length(a, 0, "w", self.metre * 120.)?;
        let h = self.length(a, 1, "h", w * 0.12)?;
        let depth = self.length(a, 2, "depth", h * 1.5)?;
        let layers = a.count_or(99, "layers", 3)? as usize;
        if layers > 6 {
            return Err("layers must be between 1 and 6".into());
        }
        let base = color(a, "color", [0.125, 0.20, 0.205])?;
        let samples = 64 << self.detail;
        generation::rings("ridge", 8, (samples + 1) * layers, 2 * layers)?;
        let band = depth / layers as f64;
        for layer in 0..layers {
            let t = layer as f64 / (layers - 1).max(1) as f64;
            let height = if layers == 1 { h } else { h * (0.51 + t * 0.49) };
            let slot = self.surface(&format!("range_{}", layer + 1), blend(base, AIR, t as f32 * 0.56), 0.);
            // Refine by midpoint displacement. A local stream keeps the other
            // ranges fixed when increasing the number of samples.
            let mut rng = Rng(self.rng.0.wrapping_add(layer as u32));
            let mut peaks = vec![0.; samples + 1];
            for i in (0..=samples).step_by(samples / 8) {
                peaks[i] = rng.range(0.42, 0.86);
            }
            let phase = rng.range(0., TAU);
            let mut stride = samples / 8;
            let mut scale = 0.19;
            while stride > 1 {
                for i in (0..samples).step_by(stride) {
                    peaks[i + stride / 2] = (peaks[i] + peaks[i + stride]) * 0.5 + rng.range(-scale, scale);
                }
                stride /= 2;
                scale *= 0.54;
            }
            let max = peaks.iter().copied().fold(0., f64::max);
            let mut rings = Vec::with_capacity(samples + 1);
            for (i, peak) in peaks.into_iter().enumerate() {
                let u = i as f64 / samples as f64;
                let x = (u - 0.5) * w;
                let lo = layer as f64 * band - depth / 2.;
                let crest = 0.54 + 0.095 * (phase + u * 31.).sin() + 0.045 * (u * 84.).sin();
                let z = height * peak.max(0.11) / max;
                let span = if layer + 1 < layers { band * 0.998 } else { band };
                let p = |y: f64, slope: f64| [x, lo + y * span, z * slope];
                rings.push(vec![
                    p(0., 0.),
                    p(1., 0.),
                    p(1., 0.03),
                    p(crest + (1. - crest) * 0.42, 0.51),
                    p(crest, 1.),
                    p(crest * 0.74, 0.69),
                    p(crest * 0.39, 0.28),
                    p(0., 0.03),
                ]);
            }
            self.add(slot, &loft_rings(&rings, false));
        }
        Ok(())
    }
}

fn blocks_budget(kind: &str, count: usize, sections: usize) -> Result<(), String> {
    if count > MAX_BLOCKS {
        return Err(format!("more than {MAX_BLOCKS} blocks, increase tile or step"));
    }
    // A chamfered block has three four-sided rings and two cap centres.
    generation::rings(kind, 1, count * 14 + 3 * (sections * 4 + 2), 0)
}

fn divisions(length: f64, step: f64) -> usize {
    (length / step).round().clamp(1., (MAX_BLOCKS + 1) as f64) as usize
}

fn rectangle(x0: f64, x1: f64, y0: f64, y1: f64) -> [Vec3; 4] {
    [
        Vec3::new(x0, y0, 0.),
        Vec3::new(x1, y0, 0.),
        Vec3::new(x1, y1, 0.),
        Vec3::new(x0, y1, 0.),
    ]
}

impl Site {
    fn tones(&mut self, color: Color) -> [u32; 3] {
        [
            self.surface("stone", color, 13.),
            self.surface("warm", tint([color[0], color[1] * 0.97, color[2] * 0.93], 1.10), 13.),
            self.surface("cool", tint([color[0] * 0.94, color[1], color[2]], 0.93), 13.),
        ]
    }

    // Recess each paving unit half a joint. The upper arris catches grazing
    // light, even on a trapezoid at the inside of a path bend.
    fn block(&mut self, color: u32, corners: [Vec3; 4], z: [f64; 2], gap: f64) {
        let bevel = (self.metre * if self.detail == 2 { 0.005 } else { 0.003 }).min((z[1] - z[0]) * 0.25);
        let ring = |height: f64, inset: f64| {
            (0..4)
                .map(|i| {
                    let p = corners[i];
                    let u = corners[(i + 1) % 4] - p;
                    let v = corners[(i + 3) % 4] - p;
                    let offset = (u.normalized() + v.normalized()) * inset.min(u.length().min(v.length()) * 0.20);
                    (p + offset + Vec3::Z * height).to_array()
                })
                .collect()
        };
        let rings = [
            ring(z[0], gap * 0.5),
            ring(z[1] - bevel, gap * 0.5),
            ring(z[1], gap * 0.5 + bevel),
        ];
        self.add(color, &loft_rings(&rings, false));
    }

    fn paving(&mut self, a: &EvalArgs) -> Result<(), String> {
        let m = self.metre;
        let w = self.length(a, 0, "w", 6. * m)?;
        let d = self.length(a, 1, "d", w)?;
        let h = self.length(a, 2, "h", 0.07 * m)?;
        let edge = a.f64_or(99, "curb", (0.14 * m).min(w.min(d) / 8.))?;
        if edge < 0. || 2. * edge >= w.min(d) {
            return Err("curb must be nonnegative and less than half of both dimensions".into());
        }
        let [tw, td] = match a.kw.get("tile") {
            None => [0.8 * m, 0.4 * m],
            Some(Value::Number(v)) => [*v; 2],
            Some(v @ (Value::Tuple(xs) | Value::List(xs))) if xs.len() == 2 => v.as_vec2("tile")?,
            _ => return Err("tile requires a length or (width, depth)".into()),
        };
        if ![tw, td].iter().all(|v| v.is_finite() && *v > 0.) {
            return Err("tile dimensions must be positive".into());
        }
        let field = color(a, "color", [0.48, 0.435, 0.36])?;
        let border = color(a, "edge", tint(field, 0.68))?;
        let x = w / 2. - edge;
        let y = d / 2. - edge;
        let cols = divisions(2. * x, tw);
        let rows = divisions(2. * y, td);
        let offset_rows = if cols > 1 { rows / 2 } else { 0 };
        let count = cols * rows + offset_rows + if edge > 0. { 4 } else { 0 };
        blocks_budget("paving", if self.detail > 0 { count } else { 4 }, 2)?;
        let du = 2. * x / cols as f64;
        let dv = 2. * y / rows as f64;
        let gap = a.f64_or(99, "gap", (0.009 * m).min(du.min(dv) * 0.08))?;
        if gap <= 0. || gap >= du.min(dv) * 0.25 {
            return Err("gap must be positive and less than a quarter of the tile size".into());
        }
        let top = if self.detail > 0 { h * 0.80 } else { h };
        let mortar = self.surface("bed", if self.detail > 0 { tint(field, 0.42) } else { field }, 0.);
        let mut bed = make_box(w, d, top);
        bed.transform(&Mat4::from_translation(Vec3::Z * (top * 0.5)));
        self.add(mortar, &bed);
        if self.detail == 0 {
            return Ok(());
        }
        let tones = self.tones(field);
        if edge > 0. {
            let rim = self.surface("edge", border, 12.);
            for corners in [
                rectangle(-w / 2., w / 2., y, d / 2.),
                rectangle(-w / 2., w / 2., -d / 2., -y),
                rectangle(-w / 2., -x, -y, y),
                rectangle(x, w / 2., -y, y),
            ] {
                self.block(rim, corners, [top, h], gap);
            }
        }
        // Distribute the nominal tile size over the opening. Running-bond
        // courses end with half blocks rather than thin cut-off slivers.
        for row in 0..rows {
            let stagger = (row % 2 == 1 && cols > 1) as usize;
            let y0 = -y + row as f64 * dv;
            for col in 0..cols + stagger {
                let x0 = -x + (col as f64 - stagger as f64 * 0.5) * du;
                let corners = rectangle(x0.max(-x), (x0 + du).min(x), y0, y0 + dv);
                let slot = tones[self.rng.range(0., 3.) as usize];
                self.block(slot, corners, [top, h], gap);
            }
        }
        Ok(())
    }
}

// Every cross-section is shared by the incoming and outgoing spans. Its
// offset vector is a miter: projected onto either span's normal, it is one
// unit long. Thus the walk and both curbs stay parallel through a turn.
#[derive(Clone, Copy)]
struct Section {
    p: Vec3,
    offset: Vec3,
}

impl Section {
    fn point(self, side: f64) -> Vec3 {
        self.p + self.offset * side
    }
}

fn footprint(ab: &[Section], sides: [f64; 2]) -> [Vec3; 4] {
    let [right, left] = sides;
    [
        ab[0].point(right),
        ab[1].point(right),
        ab[1].point(left),
        ab[0].point(left),
    ]
}

fn separated(a: &[Vec3; 4], b: &[Vec3; 4]) -> bool {
    (0..4).any(|i| {
        let e = a[(i + 1) % 4] - a[i];
        b.iter().all(|&p| e.cross(p - a[i]).z < 0.)
    })
}

fn track(points: &[Vec3], radius: f64) -> Result<Vec<Section>, String> {
    if points.len() < 2 {
        return Err("path needs at least two distinct points".into());
    }
    let dirs: Vec<_> = points.windows(2).map(|p| (p[1] - p[0]).normalized()).collect();
    let mut sections = Vec::with_capacity(points.len());
    for (i, &p) in points.iter().enumerate() {
        let before = dirs[i.saturating_sub(1)];
        let after = dirs[i.min(dirs.len() - 1)];
        let dot = before.dot(after);
        if dot < -0.94 {
            return Err("path reverses direction, use a wider turn".into());
        }
        let offset = Vec3::Z.cross(before + after) / (1. + dot);
        sections.push(Section { p, offset });
    }
    let mut spans = Vec::new();
    for (ab, dir) in sections.windows(2).zip(dirs) {
        let quad = footprint(ab, [-radius, radius]);
        let min_length = ((ab[1].p - ab[0].p).length() * 0.05).max(1e-5);
        if (quad[1] - quad[0]).dot(dir) < min_length || (quad[2] - quad[3]).dot(dir) < min_length {
            return Err("path is too wide at a turn, reduce w or lengthen the segment".into());
        }
        // At most 127 spans. Test full widths, including the curbs.
        if spans
            .iter()
            .rev()
            .skip(1)
            .any(|other| !separated(other, &quad) && !separated(&quad, other))
        {
            return Err("path crosses or overlaps itself".into());
        }
        spans.push(quad);
    }
    Ok(sections)
}

impl Site {
    fn strip(&mut self, a: &EvalArgs, kind: &str) -> Result<(), String> {
        let m = self.metre;
        let (width, curb, pitch, rgb) = match kind {
            "path" => (1.4, 0.10, 0.7, [0.43, 0.385, 0.305]),
            "road" => (5.6, 0.16, 1., [0.085, 0.09, 0.095]),
            _ => (0.16, 0., 1., [0.415, 0.40, 0.36]),
        };
        let w = self.length(a, 1, "w", width * m)?;
        let h = self.length(a, 2, "h", if kind == "curb" { 0.14 * m } else { 0.07 * m })?;
        let step = self.length(a, 99, "step", pitch * m)?;
        let edge = a.f64_or(99, "curb", (curb * m).min(w * 0.25))?;
        if !(0.0..=w).contains(&edge) {
            return Err("curb width must be between 0 and w".into());
        }
        let mut points = if kind == "curb" {
            let half = self.length(a, 0, "length", 8. * m)? * 0.5;
            vec![-Vec3::X * half, Vec3::X * half]
        } else {
            let Some(Value::List(pts)) = a.get(0, "path") else {
                return Err("expected path=[(x,y), ...]".into());
            };
            if pts.len() > 128 {
                return Err("path may have at most 128 points".into());
            }
            pts.iter()
                .map(|v| match v {
                    Value::Tuple(xs) | Value::List(xs) if xs.len() == 2 => {
                        let [x, y] = v.as_vec2("path")?;
                        if x.abs().max(y.abs()) > 1e6 * m {
                            return Err("path coordinates must be within 1000 km of the origin".into());
                        }
                        Ok(Vec3::new(x, y, 0.))
                    }
                    _ => Err("each path point must be an (x,y) pair".to_string()),
                })
                .collect::<Result<Vec<_>, String>>()?
        };
        generation::clean_path(&mut points, false);
        let half = 0.5 * w;
        let sections = track(&points, half + edge)?;
        let counts: Vec<_> = points
            .windows(2)
            .map(|p| divisions((p[1] - p[0]).length(), step))
            .collect();
        let courses = (kind != "road") as usize + 2 * (edge > 0.) as usize;
        let blocks = if self.detail == 0 {
            0
        } else {
            counts.iter().sum::<usize>() * courses
        };
        blocks_budget(kind, blocks, sections.len())?;
        let field = color(a, "color", rgb)?;
        let border = color(a, "edge", [0.38, 0.36, 0.33])?;
        let bed = if kind == "road" {
            self.surface("asphalt", field, 32.)
        } else {
            self.surface("bed", if self.detail > 0 { tint(field, 0.5) } else { field }, 0.)
        };
        let stones = (kind != "road" && self.detail > 0).then(|| self.tones(field));
        self.course(&sections, &counts, [-half, half], h, bed, stones);
        if edge > 0. {
            let rise = if kind == "road" { 0.105 * m } else { 0.022 * m };
            let rim = self.surface("curb", if self.detail > 0 { tint(border, 0.65) } else { border }, 0.);
            let caps = (self.detail > 0).then(|| {
                [
                    self.surface("coping", border, 15.),
                    self.surface("coping_light", tint(border, 1.08), 15.),
                    self.surface("coping_dark", tint(border, 0.91), 15.),
                ]
            });
            for sides in [[-half - edge, -half], [half, half + edge]] {
                self.course(&sections, &counts, sides, h + rise, rim, caps);
            }
        }
        Ok(())
    }

    fn course(
        &mut self,
        sections: &[Section],
        counts: &[usize],
        sides: [f64; 2],
        h: f64,
        bed: u32,
        caps: Option<[u32; 3]>,
    ) {
        let top = if caps.is_some() { 0.80 * h } else { h };
        let rings: Vec<_> = sections
            .iter()
            .map(|s| {
                let right = s.point(sides[0]);
                let left = s.point(sides[1]);
                [right, left, left + Vec3::Z * top, right + Vec3::Z * top]
                    .map(Vec3::to_array)
                    .to_vec()
            })
            .collect();
        self.add(bed, &loft_rings(&rings, false));
        let Some(tones) = caps else { return };
        for (ab, &n) in sections.windows(2).zip(counts) {
            let [r0, r1, l1, l0] = footprint(ab, sides);
            for i in 0..n {
                let u = i as f64 / n as f64;
                let v = (i + 1) as f64 / n as f64;
                let corners = [r0.lerp(r1, u), r0.lerp(r1, v), l0.lerp(l1, v), l0.lerp(l1, u)];
                let color = tones[self.rng.range(0., 3.) as usize];
                self.block(color, corners, [top, h], self.metre * 0.007);
            }
        }
    }
}

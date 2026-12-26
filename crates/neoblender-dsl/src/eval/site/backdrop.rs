//! Solid surroundings with real openings. X runs across each facade, Y
//! goes through the opening and Z starts at the ground.
use super::{
    blend, color, divisions, generation, radial, rectangle, tint, EvalArgs, Rng, Site, Value, AIR, MAX_BLOCKS,
};
use neoblender_ir::{Mat4, Vec3};
use neoblender_kernel::{loft_rings, make_box};
use std::f64::consts::{FRAC_PI_2, TAU};

impl Site {
    // Reuse the bevelled paving block in the XZ plane. Build the return
    // face as well so either entrance can be shown at an oblique angle.
    fn facing(&mut self, slot: u32, profile: [Vec3; 4], thickness: [f64; 2], gap: f64) {
        for side in [-1., 1.] {
            let start = self.mesh.positions.len();
            let first = self.mesh.indices.len();
            self.block(slot, profile, thickness, gap);
            for p in &mut self.mesh.positions[start..] {
                *p = [p[0], p[2] * side, p[1]];
            }
            if side > 0. {
                for tri in &mut self.mesh.indices[first..] {
                    tri.swap(1, 2);
                }
            }
        }
    }

    pub(super) fn masonry(&mut self, a: &EvalArgs) -> Result<(), String> {
        let w = self.length(a, 0, "w", 6. * self.metre)?;
        let h = self.length(a, 1, "h", 3. * self.metre)?;
        let depth = self.length(a, 2, "depth", 0.34 * self.metre)?;
        let [bw, bh] = match a.kw.get("tile") {
            None => [0.52 * self.metre, 0.23 * self.metre],
            Some(v @ (Value::Tuple(xs) | Value::List(xs))) if xs.len() == 2 => v.as_vec2("tile")?,
            _ => return Err("tile requires (width, height)".into()),
        };
        if bw <= 0. || bh <= 0. {
            return Err("tile dimensions must be positive".into());
        }
        let gap = a.f64_or(99, "gap", (0.011 * self.metre).min(bw.min(bh) * 0.08))?;
        if gap <= 0. || gap >= bw.min(bh) * 0.25 {
            return Err("gap must be positive and less than a quarter of the tile size".into());
        }
        let brick = color(a, "color", [0.46, 0.235, 0.142])?;
        let front = 0.5 * depth;
        let relief = depth.min(bh) * [0., 0.08, 0.13][self.detail];
        let base = front - relief;
        let bed = self.surface("mortar", if self.detail == 0 { brick } else { tint(brick, 0.54) }, 18.);
        let x = w * 0.5;
        let mut panels = Vec::new();
        if let Some(opening) = a.kw.get("opening") {
            let (Value::Tuple(v) | Value::List(v)) = opening else {
                return Err("opening requires (center_x, sill_z, width, height)".into());
            };
            let [cx, z, ow, oh] = v.as_slice() else {
                return Err("opening requires (center_x, sill_z, width, height)".into());
            };
            let cx = cx.as_f64("center_x")?;
            let sill = z.as_f64("sill_z")?;
            let ow = ow.as_f64("opening width")?;
            let head = sill + oh.as_f64("opening height")?;
            let left = cx - ow * 0.5;
            let right = cx + ow * 0.5;
            let min = 0.0001 * self.metre;
            if ow < min
                || left + x < min
                || x - right < min
                || (sill != 0. && sill < min)
                || head - sill < min
                || h - head < min
            {
                return Err(
                    "opening must fit within the wall, leaving jambs and a lintel. Set sill_z=0 for a doorway".into(),
                );
            }
            // A single mitred solid. Leaving the bottom ring open makes a
            // door, closing the loop creates a sill under a window.
            let section = |ox, oz, ix, iz| vec![[ox, -base, oz], [ox, base, oz], [ix, base, iz], [ix, -base, iz]];
            let rings = [
                section(-x, 0., left, sill),
                section(-x, h, left, head),
                section(x, h, right, head),
                section(x, 0., right, sill),
            ];
            self.add(bed, &loft_rings(&rings, sill > 0.));
            if sill > 0. {
                panels.push([-x, x, 0., sill]);
            }
            panels.extend([[-x, left, sill, head], [right, x, sill, head], [-x, x, head, h]]);
        } else {
            let mut wall = make_box(w, 2. * base, h);
            wall.transform(&Mat4::from_translation(Vec3::Z * (h * 0.5)));
            self.add(bed, &wall);
            panels.push([-x, x, 0., h]);
        }
        if self.detail == 0 {
            return Ok(());
        }
        let tones = self.tones(brick);
        let mut count = 0;
        for [lo, hi, bottom, top] in panels {
            let nx = divisions(hi - lo, bw);
            let nz = divisions(top - bottom, bh);
            count += 2 * (nx * nz + if nx > 1 { nz / 2 } else { 0 });
            if count > MAX_BLOCKS {
                return Err(format!(
                    "more than {MAX_BLOCKS} blocks, increase tile size or use detail=0"
                ));
            }
            generation::rings("masonry", 1, count * 14 + 18, 0)?;
            let dx = (hi - lo) / nx as f64;
            let dz = (top - bottom) / nz as f64;
            for j in 0..nz {
                let stagger = usize::from(nx > 1 && j % 2 == 1);
                let z = bottom + dz * j as f64;
                for i in 0..nx + stagger {
                    let x0 = lo + dx * (i as f64 - 0.5 * stagger as f64);
                    let face = rectangle(x0.max(lo), (x0 + dx).min(hi), z, z + dz);
                    let tone = tones[self.rng.range(0., 3.) as usize];
                    let proud = if i == 0 || i == nx + stagger - 1 {
                        front
                    } else {
                        front - relief * self.rng.range(0., 0.34)
                    };
                    self.facing(tone, face, [base, proud], gap);
                }
            }
        }
        Ok(())
    }
}

impl Site {
    /// Loft along a U, from the foot of one jamb to the other. Each slice
    /// spans the entire hill in Y with the same inner clearance at both
    /// ends. No terrain, cap triangle or decorative stone fills the bore.
    pub(super) fn tunnel(&mut self, a: &EvalArgs) -> Result<(), String> {
        let w = self.length(a, 0, "w", 4. * self.metre)?;
        let h = self.length(a, 1, "h", w * 1.15)?;
        let depth = self.length(a, 2, "depth", w * 2.8)?;
        let span = self.length(a, 99, "span", w * 4.4)?;
        let rise = self.length(a, 99, "rise", h * 2.15)?;
        if span < w * 2. || rise < h * 1.35 {
            return Err("leave hillside around the opening with span >= 2*w and rise >= 1.35*h".into());
        }
        let grass = color(a, "color", [0.155, 0.252, 0.071])?;
        let rock = color(a, "stone", [0.455, 0.407, 0.31])?;
        let hill = self.surface("slope", grass, (16. * self.metre / w) as f32);
        let bore = self.surface("lining", tint(rock, 0.39), 14.);
        let tones = self.tones(rock);
        let scrub = self.surface("scrub", tint(grass, 0.62), 0.);
        let tips = self.surface("grass", tint(grass, 1.32), 0.);
        let radius = w * 0.5;
        let arch_h = radius.min(h * 0.58);
        let spring = h - arch_h;
        let trim = 0.115 * w.min(h);
        let front = depth * 0.5;
        let bed = front - trim.min(depth * 0.16);
        let half_arc = [5, 8, 11][self.detail];
        let jamb = [2, 4, 6][self.detail];
        let half = half_arc + jamb;
        let cuts = [8, 14, 22][self.detail];
        // Each pair of slices has one pair of facing stones and at most
        // one five-leaf tuft per terrain panel. The lining has four corners.
        generation::rings("tunnel", 1, (2 * half + 1) * (cuts * 31 + 35), 4)?;
        let mut rings = Vec::new();
        let mut lining = Vec::new();
        let mut blocks = Vec::new();
        let phase = self.rng.range(0., TAU);
        for i in 0..=2 * half {
            let signed = i as f64 - half as f64;
            let arc = (signed / half_arc as f64).clamp(-1., 1.);
            let leg = ((signed.abs() - half_arc as f64) / jamb as f64).max(0.);
            let (sin, cos) = (arc * FRAC_PI_2).sin_cos();
            let contour = |offset| {
                Vec3::new(
                    (radius + offset) * sin,
                    (spring + (arch_h + offset) * cos) * (1. - leg),
                    0.,
                )
            };
            let inside = contour(0.);
            let lining_end = contour(0.20 * trim);
            let at = |p: Vec3, y| [p.x, y, p.y];
            lining.push(vec![
                at(inside, -bed),
                at(lining_end, -bed),
                at(lining_end, bed),
                at(inside, bed),
            ]);
            blocks.push((inside, contour(trim)));
            let apron = contour(1.15 * trim);
            let width = span * 0.5;
            let shoulder = width * (0.5 * sin + 0.25 * arc * (1. + leg));
            let crest = (1. - arc.abs().powf(1.5)) * (rise - spring) + spring * (1. - leg);
            // Broaden and lift the terrain behind each stone arch. Taper
            // the toes out past the jambs and break up the ridge line.
            let mut ring = vec![at(lining_end, -bed)];
            for j in 0..=cuts {
                let t = 2. * j as f64 / cuts as f64 - 1.;
                let bulge = (1. - t * t).max(0.).powf(0.73);
                let toe = (width - apron.x.abs()) * 0.23 * leg * arc;
                let x = (apron.x + toe) * (1. - bulge) + shoulder * bulge;
                let weather = 0.11 * (phase + t * 8. + arc * 6.).sin() + self.rng.range(-0.09, 0.09);
                let rough = 1. + weather * (arc.abs() + t.abs()).min(1.);
                let z = (apron.y * (1. - bulge) + crest * bulge * rough).min(rise);
                ring.push([x, t * bed, z]);
            }
            ring.push(at(lining_end, bed));
            rings.push(ring);
        }
        self.add(hill, &loft_rings(&rings, false));
        self.add(bore, &loft_rings(&lining, false));
        for pair in blocks.windows(2) {
            let [(a, b), (c, d)] = [pair[0], pair[1]];
            let slot = tones[self.rng.range(0., 3.) as usize];
            self.facing(slot, [a, b, d, c], [bed, front], trim * 0.053);
        }
        if self.detail > 0 {
            // Scatter small rooted tufts on the actual slope triangles,
            // keeping the portal, ridge silhouette and ground line clear.
            for pair in rings.windows(2) {
                for j in 2..cuts {
                    if self.rng.range(0., 1.) > 0.28 {
                        continue;
                    }
                    let p = Vec3::from_array(pair[0][j]);
                    let q = Vec3::from_array(pair[0][j + 1]);
                    let r = Vec3::from_array(pair[1][j + 1]);
                    let scale = (p - q).length().min(trim).min((r - q).length());
                    let len = scale * self.rng.range(0.25, 0.76);
                    let root = p
                        .lerp(q, self.rng.range(0.24, 0.76))
                        .lerp(r, self.rng.range(0.25, 0.74));
                    if root.z < len
                        || root.z + 2. * len > rise
                        || root.x.abs() + len > span * 0.5
                        || root.y.abs() + len > bed
                    {
                        continue;
                    }
                    for k in 0..5 {
                        let dir = radial(k as f64 * 2.4);
                        let stem = root.lerp(q, 0.015 * k as f64);
                        self.leaf(
                            if k < 3 { scrub } else { tips },
                            stem,
                            (dir * 0.52 + Vec3::Z) * len,
                            Vec3::Z.cross(dir) * (0.16 * len),
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

impl Site {
    /// A staggered belt of vegetation. Keep the stand layout independent
    /// of twig detail and vary both silhouette and aerial perspective.
    pub(super) fn grove(&mut self, a: &EvalArgs) -> Result<(), String> {
        let width = self.length(a, 0, "w", 16. * self.metre)?;
        let height = self.length(a, 1, "h", 5. * self.metre)?;
        let depth = self.length(a, 2, "depth", height * 0.9)?;
        let bamboo = match a.str_or(99, "kind", "wood")?.as_str() {
            "wood" => false,
            "bamboo" => true,
            _ => return Err("kind must be \"wood\" or \"bamboo\"".into()),
        };
        let density = if bamboo { 5.6 } else { 3.4 };
        let default = (density * width / height).round().clamp(3., 24.) as u32;
        let count = a.count_or(99, "count", default)? as usize;
        let layers = a.count_or(99, "layers", 2)? as usize;
        if count > 32 || layers > 4 || count * layers > 96 {
            return Err("use at most 32 plants per layer, 4 layers and 96 plants total".into());
        }
        let green = color(
            a,
            "color",
            if bamboo {
                [0.136, 0.247, 0.071]
            } else {
                [0.099, 0.19, 0.073]
            },
        )?;
        let wood = if bamboo {
            [0.233, 0.308, 0.085]
        } else {
            [0.116, 0.080, 0.046]
        };
        let detail = self.detail;
        let boughs = [5, 7, 9][detail];
        let sprays = [2, 3, 4][detail];
        let leaves = [5, 7, 10][detail];
        // At most 27 eight-sided stem rings plus branch and leaf budgets.
        let vertices = 218 + boughs * (20 + sprays * (20 + leaves * 6));
        generation::rings("grove", 1, vertices * count * layers, 0)?;

        // Grow near unit height, then fit the complete stand into the
        // requested box. Tapered roots all terminate on the same ground.
        let mut layout = Rng(self.rng.0 ^ 0x347a8eb3);
        for layer in 0..layers {
            let t = layer as f64 / (layers - 1).max(1) as f64;
            let haze = |c| blend(c, AIR, t as f32 * 0.37);
            let bark = self.surface(&format!("stems_{}", layer + 1), haze(wood), 0.);
            let shade = self.surface(&format!("shade_{}", layer + 1), haze(tint(green, 0.64)), 0.);
            let leaf = self.surface(&format!("leaves_{}", layer + 1), haze(green), 0.);
            let tip = self.surface(&format!("tips_{}", layer + 1), haze(tint(green, 1.48)), 0.);
            for i in 0..count {
                let x = (i as f64 + 0.32 + 0.36 * (layer % 2) as f64 + layout.range(-0.27, 0.27)) / count as f64;
                let y = (layer as f64 + layout.range(0.22, 0.78)) / layers as f64;
                let root = Vec3::new(x * width / height, y * depth / height, 0.);
                let h = (0.76 + t * 0.24) * layout.range(0.70, 1.);
                let twist = layout.range(0., TAU);
                let lean = radial(twist) * (h * layout.range(0.02, 0.135));
                let stem = |u: f64| root + lean * (u * u) + Vec3::Z * (h * u);
                let base = (if bamboo { 0.011 } else { 0.029 }) * h;
                let radius = |u: f64| base * (1. - (if bamboo { 0.58 } else { 0.88 }) * u);
                let ring = |u: f64, scale: f64| {
                    (0..8)
                        .map(|j| (stem(u) + radial(TAU * j as f64 / 8.) * (radius(u) * scale)).to_array())
                        .collect()
                };
                let mut trunk = vec![ring(0., 1.17)];
                for j in 1..9 {
                    let u = j as f64 / 9.;
                    if bamboo && detail > 0 {
                        trunk.push(ring(u - 0.009, 1.));
                        trunk.push(ring(u, 1.24));
                        trunk.push(ring(u + 0.009, 1.));
                    } else {
                        trunk.push(ring(u, 1.));
                    }
                }
                trunk.push(ring(1., 1.));
                self.add(bark, &loft_rings(&trunk, false));

                for j in 0..boughs {
                    let frac = j as f64 / (boughs - 1) as f64;
                    let u = (3. + frac * 5.) / 9.;
                    let origin = stem(u);
                    let az = twist + j as f64 * 2.4;
                    let reach = (if bamboo { 0.115 } else { 0.194 }) * h * (1. - frac * 0.56);
                    let bud = origin
                        + radial(az) * (reach * self.rng.range(0.68, 1.2))
                        + Vec3::Z * (h * self.rng.range(0.05, 0.14));
                    self.branch(bark, origin, bud, radius(u) * 0.46, h * 0.002);
                    for k in 0..sprays {
                        let yaw = az + 1.85 * (k as f64 / (sprays - 1) as f64 - 0.5);
                        let joint = origin.lerp(bud, self.rng.range(0.54, 1.));
                        let end = joint + radial(yaw) * (reach * 0.55) + Vec3::Z * (h * self.rng.range(-0.042, 0.105));
                        self.branch(bark, joint, end, h * 0.0024, h * 0.001);
                        let light = frac * 0.48 + self.rng.range(0., 0.82);
                        for _ in 0..leaves {
                            let stem = joint.lerp(end, self.rng.range(0.3, 1.));
                            let dir = radial(yaw + self.rng.range(-2.2, 2.2));
                            let len = h * [0.16, 0.129, 0.103][detail] * self.rng.range(0.61, 1.26);
                            let tilt = if bamboo {
                                self.rng.range(-0.90, 0.24)
                            } else {
                                self.rng.range(-0.47, 1.10)
                            };
                            let axis = (dir + Vec3::Z * tilt).normalized() * len;
                            let blade = if bamboo { 0.085 } else { 0.33 };
                            let side = (Vec3::Z.cross(dir) + Vec3::Z * self.rng.range(-0.59, 0.59)) * (len * blade);
                            let b = light + self.rng.range(-0.25, 0.25);
                            let slot = if b < 0.43 {
                                shade
                            } else if b < 0.94 {
                                leaf
                            } else {
                                tip
                            };
                            self.leaf(slot, stem, axis, side);
                        }
                    }
                }
            }
        }
        let bounds = self.mesh.aabb();
        let s = bounds.size();
        let center = Vec3::new(bounds.center().x, bounds.center().y, bounds.min.z);
        let scale = Vec3::new(width / s.x, depth / s.y, height / s.z);
        for p in &mut self.mesh.positions {
            *p = (Vec3::from_array(*p) - center).mul_elem(scale).to_array();
        }
        Ok(())
    }
}

//! Scene-linear passes from one fixed-sample prepared Metal dispatch.
//! Keep this layout in sync with metal_pt.metal and bench/layers/film.py.
use super::*;

/// One entry per visible mesh in scene order, after splitting geometry blocks.
#[derive(Clone, Copy, Default)]
pub struct LayerObject {
    /// Compact, one-based object, material and root asset identities. Zero is background.
    pub ids: [u32; 3],
    pub indices: [u32; 2],
    pub holdout: bool,
    pub indirect_only: bool,
    pub catcher: bool,
    pub camera_only: bool,
    pub excluded_lights: u32,
    pub excluded_shadows: u32,
    pub deformation: bool,
    /// Offset in motion, first triangle and triangle count. Zero count means a rigid transform.
    pub projection: Option<[u32; 3]>,
}

/// Optional film features. A zero distance disables the AO visibility ray.
#[derive(Default)]
pub struct LayerSettings {
    pub crypto_depth: usize,
    pub transparent: bool,
    pub transparent_bounces: Option<u32>,
    /// Camera null events before roulette, in scene units.
    pub min_transparent_bounces: Option<u32>,
    /// Alpha cutoff used by first-sample depth, index and vector passes.
    pub pass_alpha_threshold: Option<f32>,
    /// Three x,y,w projections (current, previous, next) per rigid block or deforming triangle.
    pub motion: Vec<[[f32; 4]; 9]>,
    pub ao_distance: f32,
    /// Additional homogeneous medium events after the first sampled point.
    pub volume_bounces: u32,
    pub emissive_fields: Vec<EmissionField>,
    /// Half-open ranges of mesh indices in the prepared scene.
    pub assets: Vec<[u32; 2]>,
    pub instances: Vec<LayerInstance>,
    /// Optional unmodified world-space translation and random value used
    /// by Object Info. Keep procedural inputs independent of the BLAS basis.
    pub instance_info: Vec<[f32; 4]>,
}

/// Emission per unit world distance inside a convex, zero-extinction medium.
pub struct EmissionField {
    pub planes: [[f32; 4]; 6],
    pub uv: [[f32; 4]; 2],
    pub rgb: [f32; 3],
    pub mask: u32,
    pub side: usize,
    pub strength: Vec<f32>,
}

pub struct LayerInstance {
    pub asset: u32,
    pub transform: [[f32; 4]; 3],
}

pub struct LayerFilm {
    pub raw: Vec<[f32; 3]>,
    pub denoising_albedo: Vec<[f32; 3]>,
    pub denoising_normal: Vec<[f32; 3]>,
    pub passes: Vec<Vec<[f32; 3]>>,
}

pub(crate) const BASE_PLANES: usize = 23;

impl crate::lightmix::GroupPlan {
    pub(crate) fn film(objects: &[LayerObject], links: &[u32], settings: &LayerSettings) -> Result<Self, String> {
        let LayerSettings {
            crypto_depth,
            transparent,
            ao_distance,
            ..
        } = *settings;
        if !ao_distance.is_finite() || ao_distance < 0. {
            return Err("invalid AO distance".into());
        }
        if crypto_depth > 16 || links.iter().any(|&v| v > 32) {
            return Err("film depth or light link index out of range".into());
        }
        let budget = settings.transparent_bounces.unwrap_or(8);
        let threshold = settings.pass_alpha_threshold.unwrap_or(0.5);
        if !(0.0..=1.0).contains(&threshold) {
            return Err("invalid film alpha cutoff".into());
        }
        if budget > 1024 || settings.min_transparent_bounces.unwrap_or(0) > 1024 {
            return Err("transparent bounce budget out of range".into());
        }
        let mut rows = vec![[
            (1 + budget) as f32 * if transparent { 1. } else { -1. },
            ao_distance,
            0.,
            settings.volume_bounces.min(8) as f32,
        ]];
        for o in objects {
            if o.ids.iter().chain(&o.indices).any(|&id| id > 0xffffff) {
                return Err("identity not representable in float32".into());
            }
            let [a, b, c] = o.ids.map(|id| id as f32);
            let flags = o.holdout as u32
                | ((o.indirect_only as u32) << 1)
                | ((o.catcher as u32) << 2)
                | ((o.camera_only as u32) << 3)
                | ((o.deformation as u32) << 4);
            rows.push([a, b, c, flags as f32]);
            rows.push([
                (o.excluded_lights & 65535) as f32,
                (o.excluded_lights >> 16) as f32,
                o.indices[0] as f32,
                o.indices[1] as f32,
            ]);
            rows.push([
                (o.excluded_shadows & 65535) as f32,
                (o.excluded_shadows >> 16) as f32,
                threshold,
                settings.min_transparent_bounces.map_or(0., |v| (v + 1) as f32),
            ]);
        }
        if !settings.emissive_fields.is_empty() {
            // Low four bits still hold the multiple scattering budget.
            if rows.len() >= (1 << 20) || settings.emissive_fields.len() > 64 {
                return Err("emissive field table too large".into());
            }
            rows[0][3] += (rows.len() * 16) as f32;
            rows.push([settings.emissive_fields.len() as f32, 0., 0., 0.]);
            for f in &settings.emissive_fields {
                if f.side > 512
                    || f.side % 2 != 0
                    || f.side * f.side != f.strength.len()
                    || !(1..=3).contains(&f.mask)
                    || !f
                        .planes
                        .iter()
                        .chain(&f.uv)
                        .flatten()
                        .chain(&f.rgb)
                        .chain(&f.strength)
                        .all(|v| v.is_finite())
                {
                    return Err("invalid emission volume".into());
                }
                rows.push([f.rgb[0], f.rgb[1], f.rgb[2], (f.side * 4 + f.mask as usize) as f32]);
                rows.extend(f.planes);
                rows.extend(f.uv);
                rows.extend(f.strength.chunks_exact(4).map(|v| [v[0], v[1], v[2], v[3]]));
            }
        }
        if !settings.motion.is_empty() {
            // Keep the object stride unchanged. A negative cutoff links to
            // the original cutoff and the object's projection span.
            let base = rows.len() + objects.len();
            if base + settings.motion.len() * 9 > 1 << 24 {
                return Err("motion table outside exact film index range".into());
            }
            for (i, object) in objects.iter().enumerate() {
                let mut header = [threshold, 0., 0., 0.];
                if let Some([offset, first, count]) = object.projection {
                    if offset as usize + count.max(1) as usize > settings.motion.len()
                        || first as usize + count as usize > 1 << 24
                        || (count > 0) != object.deformation
                    {
                        return Err("invalid motion span".into());
                    }
                    header = [
                        threshold,
                        (base + offset as usize * 9) as f32,
                        first as f32,
                        count as f32,
                    ];
                }
                rows[3 + i * 3][2] = -(rows.len() as f32);
                rows.push(header);
            }
            for m in &settings.motion {
                if !m.iter().flatten().all(|v| v.is_finite()) {
                    return Err("nonfinite motion projection".into());
                }
                rows.extend(m);
            }
        } else if objects.iter().any(|o| o.projection.is_some()) {
            return Err("missing motion projections".into());
        }
        Ok(Self {
            names: vec![String::new(); BASE_PLANES + 3 * crypto_depth],
            indices: links.iter().map(|&bit| bit + 2).collect(),
            film_rows: rows,
            instance_ranges: Vec::new(),
        })
    }
}

impl crate::lightmix::GroupPlan {
    // The ordinary acceleration structure already contains one occurrence.
    // All additional placements reuse that surface's exact triangle range.
    fn place(
        &mut self,
        objects: &[LayerObject],
        tris: &[crate::bvh::PackedTri],
        settings: LayerSettings,
    ) -> Result<(), String> {
        if tris.len() > 0xffffff || settings.assets.len() > 0xffffff || settings.instances.len() > 8_000_000 {
            return Err("instance stream too large".into());
        }
        if tris.windows(2).any(|p| p[0].obj_idx > p[1].obj_idx) {
            return Err("placement ranges require object-ordered triangles".into());
        }
        for &[a, b] in &settings.assets {
            if a >= b || b as usize > objects.len() {
                return Err("invalid instance mesh span".into());
            }
            let start = tris.partition_point(|t| t.obj_idx < a);
            let end = tris.partition_point(|t| t.obj_idx < b);
            if start == end {
                return Err("empty instance geometry".into());
            }
            self.instance_ranges.push([start as u32, end as u32]);
        }
        let info = self.film_rows.len();
        let exact = !settings.instance_info.is_empty();
        if exact && (settings.instance_info.len() != settings.instances.len()
            || !settings.instance_info.iter().flatten().all(|v| v.is_finite()))
        {
            return Err("invalid instance shader inputs".into());
        }
        self.film_rows.reserve(settings.instance_info.len() + settings.instances.len() * 4);
        self.film_rows.extend(settings.instance_info);
        let offset = self.film_rows.len();
        if offset > 0xffffff {
            return Err("instance table offset overflow".into());
        }
        self.film_rows[0][2] = offset as f32;
        for (id, instance) in settings.instances.into_iter().enumerate() {
            let index = instance.asset as usize;
            let &[start, _] = self.instance_ranges.get(index).ok_or("placement asset out of range")?;
            if !instance.transform.iter().flatten().all(|x| x.is_finite()) {
                return Err("invalid instance transform".into());
            }
            let flag = objects[settings.assets[index][0] as usize].indirect_only;
            let row = if exact { (info + id) as f32 } else { 0. };
            self.film_rows.push([start as f32, index as f32, if flag { 2. } else { 3. }, row]);
            self.film_rows.extend(instance.transform);
        }
        Ok(())
    }
}

impl PreparedMetalStill<'_> {
    /// Film uses the fused still kernel and the LightMix allocation, exclusively.
    /// Link index zero means unrestricted. Indices 1..32 select receiver mask bits.
    pub fn render_layer(
        &mut self,
        samples: u32,
        seed: u64,
        objects: &[LayerObject],
        links: &[u32],
        settings: LayerSettings,
    ) -> Result<LayerFilm, String> {
        if samples == 0 || self.ctx.obj_inv.len() != objects.len() || self.buffers.limits.is_none() {
            return Err("expected fixed samples, one layer record per mesh and explicit still limits".into());
        }
        let mut plan = crate::lightmix::GroupPlan::film(objects, links, &settings)?;
        if !settings.instances.is_empty() {
            plan.place(objects, &self.ctx.tris, settings)?;
        }
        let g = crate::metal_pt::render(
            &self.ctx,
            &self.camera,
            Window::full(self.opts.width, self.opts.height),
            samples,
            seed as u32 ^ (seed >> 32) as u32,
            false,
            None,
            None,
            Some(&plan),
            Some(&mut self.buffers),
        )?;
        Ok(LayerFilm {
            raw: g.color,
            denoising_albedo: g.albedo,
            denoising_normal: g.normal,
            passes: g.groups,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn motion_link_preserves_cutoff_and_checks_spans() {
        let mut o = LayerObject {
            deformation: true,
            projection: Some([0, 12, 2]),
            ..Default::default()
        };
        let mut s = LayerSettings {
            motion: vec![[[0.; 4]; 9]; 2],
            pass_alpha_threshold: Some(0.25),
            ..Default::default()
        };
        let plan = crate::lightmix::GroupPlan::film(&[o], &[], &s).unwrap();
        assert_eq!(plan.film_rows[3][2], -4.);
        assert_eq!(plan.film_rows[4], [0.25, 5., 12., 2.]);
        assert_eq!(plan.film_rows.len(), 23);
        o.projection = Some([1, 12, 2]);
        assert!(crate::lightmix::GroupPlan::film(&[o], &[], &s).is_err());
        o.projection = Some([0, 12, 2]);
        s.motion[0][8][3] = f32::NAN;
        assert!(crate::lightmix::GroupPlan::film(&[o], &[], &s).is_err());
    }

    #[test]
    fn emission_fields_reject_incompatible_grids() {
        let o = LayerObject {
            camera_only: true,
            ..Default::default()
        };
        let mut settings = LayerSettings {
            volume_bounces: 2,
            emissive_fields: vec![EmissionField {
                planes: [[1., 0., 0., 1.]; 6],
                uv: [[0.; 4]; 2],
                rgb: [1., 0.5, 0.25],
                mask: 1,
                side: 2,
                strength: vec![0., 1., 2., 3.],
            }],
            ..Default::default()
        };
        let build = |s: &LayerSettings| crate::lightmix::GroupPlan::film(&[o], &[], s);
        let p = build(&settings).unwrap();
        assert_eq!(p.film_rows[0][3], 66.);
        assert_eq!(p.film_rows[1][3], 8.);
        assert_eq!(p.film_rows[4][0], 1.);
        assert_eq!(p.film_rows[5], [1., 0.5, 0.25, 9.]);
        assert_eq!(p.film_rows[14], [0., 1., 2., 3.]);
        settings.emissive_fields[0].side = 3;
        assert!(build(&settings).is_err());
        settings.emissive_fields[0].side = 2;
        settings.emissive_fields[0].strength[2] = f32::NAN;
        assert!(build(&settings).is_err());
    }

    #[test]
    fn layer_layout_and_high_bit_are_exact() {
        let o = LayerObject {
            excluded_lights: 0x80000001,
            excluded_shadows: 0x40000002,
            holdout: true,
            catcher: true,
            ..Default::default()
        };
        let settings = LayerSettings {
            crypto_depth: 6,
            transparent: true,
            ao_distance: 2.,
            volume_bounces: 12,
            min_transparent_bounces: Some(2),
            ..Default::default()
        };
        let p = crate::lightmix::GroupPlan::film(&[o], &[0, 32], &settings).unwrap();
        assert_eq!(p.names.len(), 41);
        assert_eq!(p.film_rows[0], [9., 2., 0., 8.]);
        assert_eq!(p.film_rows[1][3], 5.);
        assert_eq!(p.film_rows[2], [1., 32768., 0., 0.]);
        assert_eq!(p.film_rows[3], [2., 16384., 0.5, 3.]);
        assert!(crate::lightmix::GroupPlan::film(&[o], &[33], &settings).is_err());
        assert!(
            crate::lightmix::GroupPlan::film(
                &[o],
                &[],
                &LayerSettings {
                    crypto_depth: 17,
                    ..settings
                }
            )
            .is_err()
        );
    }
}

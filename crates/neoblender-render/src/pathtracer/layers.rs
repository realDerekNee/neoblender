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
    pub excluded_lights: u32,
}

/// Optional film features. A zero distance disables the AO visibility ray.
#[derive(Default)]
pub struct LayerSettings {
    pub crypto_depth: usize,
    pub transparent: bool,
    pub ao_distance: f32,
    /// Additional homogeneous medium events after the first sampled point.
    pub volume_bounces: u32,
    /// Half-open ranges of mesh indices in the prepared scene.
    pub assets: Vec<[u32; 2]>,
    pub instances: Vec<LayerInstance>,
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

pub(crate) const BASE_PLANES: usize = 21;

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
        let mut rows = vec![[
            transparent as u8 as f32,
            ao_distance,
            0.,
            settings.volume_bounces.min(8) as f32,
        ]];
        for o in objects {
            if o.ids.iter().chain(&o.indices).any(|&id| id > 0xffffff) {
                return Err("identity not representable in float32".into());
            }
            let [a, b, c] = o.ids.map(|id| id as f32);
            let flags = o.holdout as u32 | ((o.indirect_only as u32) << 1) | ((o.catcher as u32) << 2);
            rows.push([a, b, c, flags as f32]);
            rows.push([
                (o.excluded_lights & 65535) as f32,
                (o.excluded_lights >> 16) as f32,
                o.indices[0] as f32,
                o.indices[1] as f32,
            ]);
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
        let offset = self.film_rows.len();
        if offset > 0xffffff {
            return Err("instance table offset overflow".into());
        }
        self.film_rows[0][2] = offset as f32;
        self.film_rows.reserve(settings.instances.len() * 4);
        for instance in settings.instances {
            let index = instance.asset as usize;
            let &[start, _] = self.instance_ranges.get(index).ok_or("placement asset out of range")?;
            if !instance.transform.iter().flatten().all(|x| x.is_finite()) {
                return Err("invalid instance transform".into());
            }
            let flag = objects[settings.assets[index][0] as usize].indirect_only;
            self.film_rows
                .push([start as f32, index as f32, if flag { 2. } else { 3. }, 0.]);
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
    fn layer_layout_and_high_bit_are_exact() {
        let o = LayerObject {
            excluded_lights: 0x80000001,
            holdout: true,
            catcher: true,
            ..Default::default()
        };
        let settings = LayerSettings {
            crypto_depth: 6,
            transparent: true,
            ao_distance: 2.,
            volume_bounces: 12,
            ..Default::default()
        };
        let p = crate::lightmix::GroupPlan::film(&[o], &[0, 32], &settings).unwrap();
        assert_eq!(p.names.len(), 39);
        assert_eq!(p.film_rows[0], [1., 2., 0., 8.]);
        assert_eq!(p.film_rows[1][3], 5.);
        assert_eq!(p.film_rows[2], [1., 32768., 0., 0.]);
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

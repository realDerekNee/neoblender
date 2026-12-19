//! Scene-linear passes from one fixed-sample prepared Metal dispatch.
//! Keep this layout in sync with layer_passes.metal and bench/layers/film.py.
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

pub struct LayerFilm {
    pub raw: Vec<[f32; 3]>,
    pub denoising_albedo: Vec<[f32; 3]>,
    pub denoising_normal: Vec<[f32; 3]>,
    pub passes: Vec<Vec<[f32; 3]>>,
}

pub(crate) const BASE_PLANES: usize = 20;

impl crate::lightmix::GroupPlan {
    pub(crate) fn film(
        objects: &[LayerObject],
        links: &[u32],
        crypto_depth: usize,
        transparent: bool,
    ) -> Result<Self, String> {
        if crypto_depth > 16 || links.iter().any(|&v| v > 32) {
            return Err("film depth or light link index out of range".into());
        }
        let mut rows = vec![[transparent as u8 as f32, 0., 0., 0.]];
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
        })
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
        crypto_depth: usize,
        transparent: bool,
    ) -> Result<LayerFilm, String> {
        if samples == 0 || self.ctx.obj_inv.len() != objects.len() || self.buffers.limits.is_none() {
            return Err("expected fixed samples, one layer record per mesh and explicit still limits".into());
        }
        let plan = crate::lightmix::GroupPlan::film(objects, links, crypto_depth, transparent)?;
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
        let p = crate::lightmix::GroupPlan::film(&[o], &[0, 32], 6, true).unwrap();
        assert_eq!(p.names.len(), 38);
        assert_eq!(p.film_rows[1][3], 5.);
        assert_eq!(p.film_rows[2], [1., 32768., 0., 0.]);
        assert!(crate::lightmix::GroupPlan::film(&[o], &[33], 0, true).is_err());
        assert!(crate::lightmix::GroupPlan::film(&[o], &[], 17, true).is_err());
    }
}

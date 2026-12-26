//! Sort only the fractional hits in the current raster tile. Opaque and
//! masked hits still use a single depth test. At most eight transparent
//! layers are retained at a pixel, in front-to-back order.
use super::{backdrop, shading::Shader, GPixel, TILE};
use arrayvec::ArrayVec;

#[derive(Clone, Copy)]
struct Layer {
    hit: GPixel,
    opacity: f32,
}

type Layers = ArrayVec<Layer, 8>;

#[derive(Default)]
pub(super) struct Scratch {
    pixels: Vec<Layers>,
    touched: Vec<usize>,
}

#[derive(Default)]
pub(super) struct Overlay {
    // Premultiplied linear colour and residual background transmittance.
    pub color: Vec<[f32; 4]>,
    // Only wireframe overlays need the nearest triangle after shading.
    pub front: Vec<GPixel>,
}

fn insert(list: &mut Layers, hit: GPixel, opacity: f32) {
    let at = list.partition_point(|prior| prior.hit.z_ndc < hit.z_ndc);
    // Inclusive shared edges must not contribute twice. Raster order
    // determines the winner for an exact depth tie, as for solid faces.
    if at == list.capacity() || list.get(at).is_some_and(|prior| prior.hit.z_ndc == hit.z_ndc) {
        return;
    }
    if list.is_full() {
        list.pop();
    }
    list.insert(at, Layer { hit, opacity });
}

impl Scratch {
    pub fn add(&mut self, slot: usize, hit: GPixel, opacity: f32) {
        if self.pixels.is_empty() {
            self.pixels.resize_with(TILE * TILE, Layers::new);
        }
        let list = &mut self.pixels[slot];
        if list.is_empty() {
            self.touched.push(slot);
        }
        insert(list, hit, opacity);
    }

    pub fn resolve(
        &mut self,
        band: &[GPixel],
        output: &mut Overlay,
        shader: &Shader<'_>,
        origin: [usize; 2],
        size: [usize; 2],
        wire: bool,
        sample: [f32; 2],
    ) {
        if self.touched.is_empty() {
            return;
        }
        let [w, h] = size;
        let inv_w = 1. / w as f64;
        let inv_h = 1. / h as f64;
        for slot in self.touched.drain(..) {
            let x = origin[0] + slot % TILE;
            let y = origin[1] + slot / TILE;
            let i = (slot / TILE) * w + x;
            let opaque = band[i];
            let list = &mut self.pixels[slot];
            let bg = backdrop(
                (x as f64 + sample[0] as f64) * inv_w,
                (y as f64 + sample[1] as f64) * inv_h,
            );
            let mut pixel = [0., 0., 0., 1.];
            for &Layer { hit, opacity } in list.iter() {
                if (hit.z_ndc, hit.tri_idx) >= (opaque.z_ndc, opaque.tri_idx) {
                    break;
                }
                let color = shader.shade(hit, bg, None).color;
                let weight = pixel[3] * opacity;
                for k in 0..3 {
                    pixel[k] += weight * color[k];
                }
                pixel[3] *= 1. - opacity;
            }
            if pixel[3] < 1. {
                if output.color.is_empty() {
                    output.color.resize(band.len(), [0., 0., 0., 1.]);
                    if wire {
                        output.front.resize(band.len(), GPixel::default());
                    }
                }
                output.color[i] = pixel;
                if wire {
                    output.front[i] = list[0].hit;
                }
            }
            list.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nearest_eight_layers_win_in_either_order() {
        for reverse in [false, true] {
            let mut stack = Layers::new();
            for i in 0..18 {
                let k = if reverse { 17 - i } else { i };
                let hit = GPixel {
                    z_ndc: k as f32 / 18.,
                    tri_idx: k,
                    ..Default::default()
                };
                insert(&mut stack, hit, 0.5);
                insert(&mut stack, hit, 0.125);
            }
            assert_eq!(stack.len(), 8);
            for (i, layer) in stack.iter().enumerate() {
                assert_eq!(layer.hit.tri_idx, i as u32);
                assert_eq!(layer.opacity, 0.5);
            }
        }
    }
}

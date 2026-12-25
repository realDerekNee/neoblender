//! Subpixel offsets are applied to pixel centres in the rasterizer. All
//! samples use the same projected triangles, tile lists and contact map.
use super::ImageBuffer;
use crate::image::hdr_to_rgba8;
use rayon::prelude::*;

/// Number of subpixel evaluations for each Studio still or filmstrip pixel.
/// More samples improve silhouette, texture and highlight antialiasing.
/// Sample order and locations are fixed across workers and frames.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum StudioSamples {
    /// The original centre sample. Fastest for interactive editing.
    #[default]
    One = 1,
    /// Rotated four-point pattern.
    Four = 4,
    /// Sixteen points stratified along both axes and in a 4 × 4 grid.
    Sixteen = 16,
}

impl TryFrom<u32> for StudioSamples {
    type Error = &'static str;
    fn try_from(n: u32) -> Result<Self, Self::Error> {
        match n {
            1 => Ok(Self::One),
            4 => Ok(Self::Four),
            16 => Ok(Self::Sixteen),
            _ => Err("Studio samples must be 1, 4 or 16"),
        }
    }
}

const fn pattern<const N: usize>(columns: [u8; N]) -> [[f32; 2]; N] {
    let mut points = [[0.; 2]; N];
    let mut i = 0;
    while i < N {
        points[i] = [(columns[i] as f32 + 0.5) / N as f32, (i as f32 + 0.5) / N as f32];
        i += 1;
    }
    points
}

impl StudioSamples {
    pub(super) fn points(self) -> &'static [[f32; 2]] {
        match self {
            Self::One => &[[0.5, 0.5]],
            Self::Four => &const { pattern([1, 3, 0, 2]) },
            Self::Sixteen => &const { pattern([2, 6, 15, 11, 3, 7, 14, 10, 5, 1, 8, 12, 4, 0, 9, 13]) },
        }
    }
}

/// Stream one subpixel pass at a time. A sampled image needs just one
/// extra linear RGB sum per output pixel, independent of sample count.
/// Single-sample views can go straight to the display transform.
pub(super) struct Film {
    pub image: ImageBuffer,
    sums: Vec<[f32; 3]>,
    count: usize,
}

impl Film {
    pub fn new(width: u32, height: u32, count: usize) -> Self {
        let n = width as usize * height as usize;
        Self {
            image: ImageBuffer {
                width,
                height,
                rgba: vec![0; n * 4],
            },
            sums: if count > 1 { vec![[0.; 3]; n] } else { Vec::new() },
            count,
        }
    }

    pub fn rows(&mut self, pass: usize) -> impl IndexedParallelIterator<Item = Row<'_>> {
        let w = self.image.width as usize;
        let last = pass + 1 == self.count;
        let weight = 1. / self.count as f32;
        let empty = if self.sums.is_empty() {
            self.image.height as usize
        } else {
            0
        };
        let sums = self
            .sums
            .par_chunks_mut(w)
            .map(Some)
            .chain((0..empty).into_par_iter().map(|_| None));
        self.image
            .rgba
            .par_chunks_mut(w * 4)
            .zip_eq(sums)
            .map(move |(rgba, sums)| Row {
                rgba,
                sums,
                last,
                weight,
            })
    }
}

pub(super) struct Row<'a> {
    rgba: &'a mut [u8],
    sums: Option<&'a mut [[f32; 3]]>,
    last: bool,
    weight: f32,
}

impl Row<'_> {
    #[inline(always)]
    pub fn add(&mut self, x: usize, mut color: [f32; 3]) {
        if let Some(ref mut sums) = self.sums {
            let sum = &mut sums[x];
            for k in 0..3 {
                sum[k] += color[k];
            }
            if !self.last {
                return;
            }
            color = sum.map(|v| v * self.weight);
        }
        self.rgba[x * 4..x * 4 + 4].copy_from_slice(&hdr_to_rgba8(color, 1.05));
    }
}

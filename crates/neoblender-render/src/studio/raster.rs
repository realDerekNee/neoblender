//! The edge and depth calculations are identical for all materials.
//! Specialize the store operation per triangle so opaque surfaces
//! don't pay for coverage sampling at every pixel.
use super::{GPixel, ScreenTri, TILE};

pub(super) struct Tile<'a> {
    pub band: &'a mut [GPixel],
    pub x0: usize,
    pub y0: usize,
    pub tw: usize,
    pub th: usize,
    pub wu: usize,
    pub sample: [f32; 2],
}

impl Tile<'_> {
    #[inline(always)]
    pub fn draw<const MERGE: bool>(
        &mut self,
        st: &ScreenTri,
        tri_u32: u32,
        mut store: impl FnMut(&mut GPixel, GPixel, usize),
    ) {
        let &mut Self {
            ref mut band,
            x0,
            y0,
            tw,
            th,
            wu,
            sample,
        } = self;
        let bx0 = (st.min_x as usize).max(x0);
        let bx1 = (st.max_x as usize).min(x0 + tw - 1);
        let by0 = (st.min_y as usize).max(y0);
        let by1 = (st.max_y as usize).min(y0 + th - 1);

        // Edge functions: e_i(p) = (p - v_j) x (v_k - v_j)
        let (vx0, vy0) = (st.sx[0], st.sy[0]);
        let (vx1, vy1) = (st.sx[1], st.sy[1]);
        let (vx2, vy2) = (st.sx[2], st.sy[2]);

        let a0 = vy1 - vy2;
        let b0 = vx2 - vx1;
        let a1 = vy2 - vy0;
        let b1 = vx0 - vx2;
        let a2 = vy0 - vy1;
        let b2 = vx1 - vx0;

        let start_x = bx0 as f32 + sample[0];
        let start_y = by0 as f32 + sample[1];

        // Positive inside for positive-area triangle: (vx1-vx0)*(vy2-vy0) - (vy1-vy0)*(vx2-vx0) > 0
        // e_i(p) = (v_k - v_j) x (p - v_j) = (vx_k - vx_j)*(py - vy_j) - (vy_k - vy_j)*(px - vx_j)
        let mut row_e0 = (vx2 - vx1) * (start_y - vy1) - (vy2 - vy1) * (start_x - vx1);
        let mut row_e1 = (vx0 - vx2) * (start_y - vy2) - (vy0 - vy2) * (start_x - vx2);
        let mut row_e2 = (vx1 - vx0) * (start_y - vy0) - (vy1 - vy0) * (start_x - vx0);

        // d/dx = -(vy_k - vy_j) = vy_j - vy_k = a_i; d/dy = vx_k - vx_j = b_i
        let dx0 = a0;
        let dy0 = b0;
        let dx1 = a1;
        let dy1 = b1;
        let dx2 = a2;
        let dy2 = b2;

        // Tiny negative tolerance bridges FP accumulation drift along shared triangle diagonals
        const EDGE_EPS: f32 = -1e-2;
        for py in by0..=by1 {
            let mut e0 = row_e0;
            let mut e1 = row_e1;
            let mut e2 = row_e2;
            let ly = (py - y0) * wu;
            for px in bx0..=bx1 {
                if e0 >= EDGE_EPS && e1 >= EDGE_EPS && e2 >= EDGE_EPS {
                    let l0 = (e0 * st.inv_area).max(0.0);
                    let l1 = (e1 * st.inv_area).max(0.0);
                    let l2 = (1.0 - l0 - l1).max(0.0);
                    let z = l0 * st.sz[0] + l1 * st.sz[1] + l2 * st.sz[2];
                    let slot = &mut band[ly + px];
                    // The normal pass is already in triangle order. A
                    // prefilled static surface may have been drawn later in
                    // that order, so resolve exact ties by primitive ID.
                    if z >= 0.0 && z <= 1.0 && (z < slot.z_ndc || (MERGE && z == slot.z_ndc && tri_u32 < slot.tri_idx))
                    {
                        let iw0 = l0 * st.inv_w[0];
                        let iw1 = l1 * st.inv_w[1];
                        let iw2 = l2 * st.inv_w[2];
                        let inv_s = 1.0 / (iw0 + iw1 + iw2).max(1e-12);
                        let hit = GPixel {
                            z_ndc: z,
                            tri_idx: tri_u32,
                            b0: iw0 * inv_s,
                            b1: iw1 * inv_s,
                        };
                        store(slot, hit, (py - y0) * TILE + (px - x0));
                    }
                }
                e0 += dx0;
                e1 += dx1;
                e2 += dx2;
            }
            row_e0 += dy0;
            row_e1 += dy1;
            row_e2 += dy2;
        }
    }
}
